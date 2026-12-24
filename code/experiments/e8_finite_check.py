"""E8: exact finite-sample laws by the contour formula against the archived Imhof values of the first version
(relative size of the difference over models, tests, H and n)."""
import csv, glob, math, os, sys, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from p3 import finite_n as fn
ROOT = os.path.dirname(os.path.dirname(HERE))


def contour_sf(lam, w, c, k=0.02, phi=0.39, m=700):
    t = (np.arange(m) + .5) * k + 1j * phi
    q = np.cosh(t) ** 2
    z = c * q
    L = np.log1p(z[:, None] * lam).sum(1)
    u = 1 - z * (w / (1 + z[:, None] * lam)).sum(1)
    return 2 * k * (np.tanh(t) * np.exp(-L / 2) / np.sqrt(1 - q * u)).imag.sum() / math.pi


if __name__ == "__main__":
    rows, dev = [], []
    for f in glob.glob(os.path.join(sys.argv[1], "E3_rates_*.csv")):
        rows += list(csv.DictReader(open(f, encoding="utf-8")))
    nmax, new, hist = int(sys.argv[2]), {}, {}
    spec = {"fgn": lambda H: ("fgn", H), "arfima0": lambda H: ("arfima0", H - .5), "arfima1p": lambda H: ("arfima1", .5, H - .5),
            "arfima1m": lambda H: ("arfima1", -.5, H - .5)}
    worst = 0
    for r in rows:
        n, H = int(r["n"]), float(r["H"])
        if n > nmax:
            continue
        key = (r["model"], H, n, r["procedure"], r["param"])
        if key not in new:
            g = fn.make_acf(spec[r["model"]](H), n)
            if r["procedure"] == "SN":
                S = fn.SNExact(g)
                new[key] = (S.kappa, S.b2, S.scale)
            else:
                k = int(r["param"])
                C = fn.hi_design(n, k) if r["procedure"] == "HI" else fn.ewc_design(n, k)
                V = C.T @ fn._toeplitz_apply(g, C)
                V = V / V[0, 0]
                w, Q = np.linalg.eigh(V[1:, 1:])
                new[key] = (w, (Q.T @ V[1:, 0]) ** 2, None)
        lam, w, sc = new[key]
        cv = float(r["cv"])
        c = cv * sc if sc else cv * cv / int(r["param"])          # statistic^2 = k y0^2 / sum_k y_k^2
        p = contour_sf(lam, w, c)
        dev.append(abs(p - float(r["rejection_rate"])))
        hist.setdefault(r["procedure"], []).append(dev[-1])
    out = {k: [len(v), max(v)] for k, v in hist.items()}
    print(out)
    json.dump(dict(nmax=nmax, cells=len(dev), max_abs_dev=max(dev), by_test=out), open(os.path.join(ROOT, "results", "E8_finite_check.json"), "w"))
