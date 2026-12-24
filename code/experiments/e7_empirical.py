"""E7: 95% intervals for the mean of two public long-memory series (Nile minima, AD 622-1284; NBS 1-kg weighings).
usage: python e7_empirical.py nile|nbs"""
import csv, json, math, os, re, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "4"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from scipy import stats
from scipy.special import gammaln
from coscert.law import *
from coscert.gram import Gram, hi_law, ewc_law
from coscert.interval import confidence_interval, load_interval
from p3 import finite_n as fn
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results")


def load(name):
    if name == "nile":
        with open(os.path.join(ROOT, "data", "nile_minima_622_1284.csv"), newline="", encoding="utf-8") as f:
            r = list(csv.reader(f))
        return np.array([float(a[-1]) for a in r[1:]])
    s = open(os.path.join(ROOT, "data", "series", "NBSdiff1kg.R"), encoding="utf-8").read()
    s = s[s.index("c(") + 2:]
    return -20 + .01 * np.array([float(t) for t in re.findall(r"-?\d+\.?\d*", s[:s.index(")")])])


def main():
    name = sys.argv[1]
    x = load(name)
    n = len(x)
    xb, m = x.mean(), int(math.floor(n ** .65))
    d, G = fn.local_whittle(x[None], m, return_G=True)
    d, G = float(d[0]), float(G[0])
    de = float(fn.exact_local_whittle(x[None], m)[0])
    H, He = d + .5, de + .5
    Hu = min(.99, H + 1.2815515655446004 / (2 * math.sqrt(m)))
    out = dict(name=name, n=n, mean=float(xb), sd=float(x.std(ddof=1)), m=m, H_lw=H, H_elw=He, H_up=Hu, se_H=1 / (2 * math.sqrt(m)))
    Cn = ((np.cumsum(x - xb)) ** 2).sum() / n ** 2
    se = {"SN": math.sqrt(Cn / n), "HI4": math.sqrt(fn.periodogram_fourier(x[None], 4).mean() / n)}
    t = np.arange(1, n + 1)
    L = np.array([math.sqrt(2 / n) * (np.cos(math.pi * j * (t - .5) / n) * x).sum() for j in range(1, 9)])
    se["EWC8"] = math.sqrt((L ** 2).mean() / n)
    g = fn.make_acf(("arfima0", d), n)
    ex = {"SN": fn.SNExact(g), "HI4": fn.LowRankExact(g, "HI", 4), "EWC8": fn.LowRankExact(g, "EWC", 8)}
    T = {}
    for k in se:
        r = {}
        for lab, h in (("half", .5), ("lw", H), ("up", Hu)):
            S = Bridge(arb(h)) if k == "SN" else hi_law(arb(h), 4) if k == "HI4" else ewc_law(arb(h), 8)
            lo, q, hi = S.quantile(.05, 50.)
            c = math.sqrt(q)
            miss = 1 - ex[k].cdf(q) if k == "SN" else ex[k].reject_two_sided(c)
            r[lab] = dict(cv=q if k == "SN" else c, rel_halfwidth=(hi / lo - 1) / 2, ci=[xb - c * se[k], xb + c * se[k]], miss=float(miss))
        T[k] = r
    out["tests"] = T
    dc = min(max(d, -.49), .49)
    sm = math.sqrt(G * math.exp(gammaln(1 - 2 * dc) - math.log(2 * dc + 1) - gammaln(1 + dc) - gammaln(1 - dc))) * n ** (dc - .5)
    out["mac"] = [xb - 1.959963984540054 * sm, xb + 1.959963984540054 * sm]
    b = int(round(n ** .6))
    W = np.lib.stride_tricks.sliding_window_view(x - xb, b)
    wb = W.mean(1)
    Tb = np.sort(b * wb ** 2 / ((np.cumsum(W - wb[:, None], 1) ** 2).sum(1) / b ** 2))
    c = Tb[math.ceil(.95 * len(Tb)) - 1]
    out["subsampling"] = [xb - math.sqrt(c) * se["SN"], xb + math.sqrt(c) * se["SN"]]
    q = max(k for k in (12, 24, 48) if math.pi * k / n <= .4)          # low frequencies only: no short-run dynamics are modelled
    out["q"] = q
    out["lf"] = {h: confidence_interval(x, load_interval(os.path.join(RES, f"E5_interval_{q}_{h}.json"))) for h in ("0.9", "0.95", "0.99")}
    json.dump(out, open(os.path.join(RES, f"E7_{name}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


main()
