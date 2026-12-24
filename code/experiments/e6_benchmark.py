"""E6: feasible inference on the mean with unknown memory: one benchmark, every method on the same samples.
 tests <kind> <n> <part> <parts>      log(statistic / cutoff) of the ten existing methods at mean 0 and at a shifted mean
 intervals <kind> <n> <part> <parts>  the low-frequency interval, and what is needed to turn the tests into interval lengths
 adjust <n> <part> <parts>            (part = 0.. then part = -1..) the interval with its constant moved so that the worst coverage over the family is 95%
 merge                                coverage, expected length and power of every method; check against the archived counts
kind: run   12 designs per n of the archived comparison (same seeds, so its rejection counts are reproduced exactly)
      grid  the family H = .5(.05).95, .99 with AR(1) parameter in {-.5, -.25, 0, .25, .5}
      rob   dynamics and tails outside that family"""
import csv, json, math, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import gammaln
from coscert.interval import design, load_interval
from p3 import finite_n as fn
ROOT = os.path.dirname(os.path.dirname(HERE))
RES, OLD, RAW = os.path.join(ROOT, "results"), os.path.join(ROOT, "data", "archive_v1"), os.path.join(ROOT, "raw")
os.makedirs(RAW, exist_ok=True)
SEEDID = {"fgn": 1, "arfima0": 2, "arfima1p": 3, "arfima1m": 4}
C_ALT = 2.8
HGRID, PGRID = (.5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .99), (-.5, -.25, 0., .25, .5)
MAIN = [(m, H) for H in (.5, .7, .9) for m in SEEDID]
ROB = [("fgn", .65), ("fgn", .85), ("ar.35", .8), ("ma.5", .5), ("ma.5", .7), ("ma.5", .9), ("ma-.5", .5), ("ma-.5", .7), ("ma-.5", .9), ("fgn_t5", .5),
       ("fgn_t5", .7), ("fgn_t5", .9), ("ar.7", .5), ("ar.7", .7), ("ar.7", .9), ("ar-.7", .5), ("ar-.7", .7), ("ar-.7", .9)]
DES = {"run": MAIN, "rob": ROB, "grid": [(f"ar{p}", H) for H in HGRID for p in PGRID]}
REP = {"run": 20000, "rob": 20000, "grid": 10000}
Q = {100: 12, 500: 48}                       # largest angular frequency pi q/n: 0.38 and 0.30
HBAR = ("0.9", "0.95", "0.99")
# exponent e: statistic proportional to |xbar - mu|^e, so that half-length = |xbar| exp(-s/e) for data with mean zero
EXPO = {"SN-LW": 2, "SN-ELW": 2, "SN-Up": 2, "HI-LW": 1, "HI-ELW": 1, "HI-Up": 1, "ADG-MAC": 1, "Naive SN": 2, "Naive t8": 1}


def acf(name, H, n):
    d = H - .5
    if name == "fgn" or name == "fgn_t5":
        return fn.make_acf(("fgn", H), n)
    if name == "arfima0":
        return fn.make_acf(("arfima0", d), n)
    if name.startswith("ar"):
        phi = {"arfima1p": .5, "arfima1m": -.5}.get(name) or float(name[2:])
        return fn.make_acf(("arfima1", phi, d) if phi else ("arfima0", d), n)
    th = float(name[2:])                                   # x = (1 + theta L)(1 - L)^{-d} e
    g = fn.make_acf(("arfima0", d), n + 1)
    k = np.arange(n)
    return (1 + th * th) * g[k] + th * (g[np.abs(k - 1)] + g[k + 1])


def splines():
    s = json.load(open(os.path.join(OLD, "E2_sn_critical_values.json")))["cells"]
    Hs = sorted(float(h) for h in s)
    g = json.load(open(os.path.join(OLD, "E3b_fixed_cv_grid.json")))
    return CubicSpline(Hs, [s[f"{h:.2f}"]["0.950"]["q"] for h in Hs]), {k: CubicSpline(g["H"], v) for k, v in g["cv"].items()}


def samples(kind, n, i):
    """batches (X, random shift) of design i; the shift is drawn only for kind = grid"""
    name, H = DES[kind][i]
    g = acf(name, H, n)
    h = np.arange(1, n)
    sd = math.sqrt((g[0] + 2 * np.sum((1 - h / n) * g[1:])) / n)
    if kind == "run":
        rng = np.random.Generator(np.random.PCG64(77000000 + int(100 * H) * 10000 + n + SEEDID[name] * 100000))
    else:
        rng = np.random.default_rng([21 if kind == "rob" else 22, i, n])
    smp = fn.CirculantSampler(g)
    chol = np.linalg.cholesky(fn.toeplitz(g)) if name == "fgn_t5" else None
    batch, done = 500 if n == 500 else 1000, 0
    while done < REP[kind]:
        if chol is None:
            X = smp.sample(min(batch, (REP[kind] - done + 1) // 2), rng)[:REP[kind] - done]
        else:
            X = rng.standard_t(5, (batch, n)) * math.sqrt(3 / 5) @ chol.T
        done += len(X)
        yield X, sd, 3 * sd * rng.standard_normal(len(X)) if kind == "grid" else C_ALT * sd


def ssq(X, xb):
    return (np.cumsum(X - xb[:, None], 1) ** 2).sum(1) / X.shape[1] ** 2


def blocks(X, xb):
    n = X.shape[1]
    b = int(round(n ** .6))
    W = np.lib.stride_tricks.sliding_window_view(X - xb[:, None], b, axis=1)
    wb = W.mean(2)
    return b * wb ** 2 / np.maximum((np.cumsum(W - wb[:, :, None], 2) ** 2).sum(2) / b ** 2, 1e-300)


def tests(kind, n, part, parts):
    sn, cv = splines()
    m = int(math.floor(n ** .65))
    z, zu, t8 = 1.959963984540054, 1.2815515655446004, 2.306004135204166
    for i in range(part, len(DES[kind]), parts):
        out = {}
        for X, sd, sh in samples(kind, n, i):
            d, G = fn.local_whittle(X, m, return_G=True)
            de = fn.exact_local_whittle(X, m)
            xb = X.mean(1)
            Cn, shi = ssq(X, xb), np.sqrt(fn.periodogram_fourier(X, 4).mean(1) / n)
            dc = np.clip(d, -.49, .49)
            sm = np.sqrt(np.maximum(G * np.exp(gammaln(1 - 2 * dc) - np.log(2 * dc + 1) - gammaln(1 + dc) - gammaln(1 - dc)), 1e-300)) * n ** (dc - .5)
            hl, he, hu = np.clip(d + .5, .5, .99), np.clip(de + .5, .5, .99), np.clip(d + .5 + zu / (2 * math.sqrt(m)), .5, .99)
            Tb = blocks(X, xb)
            for a in (0, 1):
                x = xb + a * sh
                T, th, tm = n * x * x / Cn, np.abs(x) / shi, np.abs(x) / sm
                s = {"SN-LW": np.log(T / sn(hl)), "SN-ELW": np.log(T / sn(he)), "SN-Up": np.log(T / sn(hu)), "HI-LW": np.log(th / cv["HI|4|0.05"](hl)),
                     "HI-ELW": np.log(th / cv["HI|4|0.05"](he)), "HI-Up": np.log(th / cv["HI|4|0.05"](hu)), "ADG-MAC": np.log(tm / z),
                     "Subsampling": .05 - (Tb >= T[:, None]).mean(1), "Naive SN": np.log(T / 45.526085752448), "Naive t8": np.log(th / t8)}
                for k, v in s.items():
                    out.setdefault(f"{k}|{a}", []).append(v)
        np.savez(os.path.join(RAW, "%s_%d_%s_%s.npz" % ((kind, n) + DES[kind][i])), **{k: np.concatenate(v) for k, v in out.items()})


def intervals(kind, n, part, parts):
    LF = {h: load_interval(os.path.join(RES, f"E5_interval_{Q[n]}_{h}.json")) for h in HBAR}
    C = design(n, Q[n])
    for i in range(part, len(DES[kind]), parts):
        out, t0 = {}, time.perf_counter()
        for X, sd, _ in samples(kind, n, i):
            xb = X.mean(1)
            Cn = ssq(X, xb)
            Tb = blocks(X, xb)
            k = math.ceil(.05 * Tb.shape[1] - 1e-9)
            r = dict(xb=xb / sd, sub=np.sqrt(-np.partition(-Tb, k - 1, axis=1)[:, k - 1] * Cn / n) / sd, chk=np.log(n * xb * xb / Cn / 45.526085752448))
            Y = X @ C / (sd * math.sqrt(n))
            for h, T in LF.items():
                a, b, e = T.bounds(T.parts(Y[:, 1:]))
                r["lo" + h], r["hi" + h], r["em" + h] = Y[:, 0] - b, Y[:, 0] - a, e
            for k_, v in r.items():
                out.setdefault(k_, []).append(v)
        np.savez(os.path.join(RAW, "iv_%s_%d_%s_%s.npz" % ((kind, n) + DES[kind][i])), **{k_: np.concatenate(v) for k_, v in out.items()})
        o = {k_: np.concatenate(v) for k_, v in out.items()}
        print(kind, n, *DES[kind][i], {h: "nc %.1f len %.1f" % (100 * ((o["lo" + h] > 0) | (o["hi" + h] < 0)).mean(), (o["hi" + h] - o["lo" + h]).mean()) for h in HBAR}, "%.0fs" % (time.perf_counter() - t0), flush=True)


def adjust(n, part, parts):
    """two passes over the family with H <= Hbar: the 95% quantile of the log density ratio at the true mean, then the lengths"""
    C, fam = design(n, Q[n]), DES["grid"]
    LF = {h: load_interval(os.path.join(RES, f"E5_interval_{Q[n]}_{h}.json")) for h in HBAR}
    f = os.path.join(RAW, "adj_%d_%s.json")
    if part >= 0:                                         # first pass
        out = {}
        for i in range(part, len(fam), parts):
            e = {h: [] for h in HBAR}
            for X, sd, _ in samples("grid", n, i):
                Y = X @ C / (sd * math.sqrt(n))
                for h, T in LF.items():
                    if fam[i][1] <= float(h):
                        e[h].append(T.excess(T.parts(Y[:, 1:]), Y[:, 0]))
            out[i] = {h: float(np.quantile(np.concatenate(v), .95)) for h, v in e.items() if v}
        json.dump(out, open(f % (n, "q%d" % part), "w"))
        return
    part = -1 - part
    qs = {}
    for k in range(parts):
        qs.update(json.load(open(f % (n, "q%d" % k))))
    assert len(qs) == len(fam)
    sh = {h: max(v[h] for v in qs.values() if h in v) for h in HBAR}
    for h, T in LF.items():
        T.ll = T.ll + sh[h]
    out = {}
    for i in range(part, len(fam), parts):
        r = {h: [] for h in HBAR}
        for X, sd, _ in samples("grid", n, i):
            Y = X @ C / (sd * math.sqrt(n))
            for h, T in LF.items():
                if fam[i][1] <= float(h):
                    a, b, _ = T.bounds(T.parts(Y[:, 1:]))
                    r[h].append(b - a)
        out[i] = {h: float(np.concatenate(v).mean()) for h, v in r.items() if v}
    json.dump(dict(shift=sh, length=out), open(f % (n, "len%d" % part), "w"))


def design_summary(kind, n, d):
    """per method: (non-coverage, mean length, power at 2.8 sd, 95% quantile of |centre|/half-length); lengths in units of sd(xbar)"""
    z = np.load(os.path.join(RAW, "%s_%d_%s_%s.npz" % ((kind, n) + d)))
    v = np.load(os.path.join(RAW, "iv_%s_%d_%s_%s.npz" % ((kind, n) + d)))
    N = REP[kind]
    assert np.allclose(z["Naive SN|0"][:N], v["chk"][:N], atol=1e-9)          # the two passes used the same samples
    out, ax = {}, np.abs(v["xb"])
    for k, e in EXPO.items():
        s0 = z[k + "|0"]
        half = ax * np.exp(-s0 / e)
        out[k] = ((s0 > 0).mean(), 2 * half.mean(), (z[k + "|1"] > 0).mean(), np.quantile(s0 / e, .95))
    s0 = z["Subsampling|0"]
    out["Subsampling"] = ((s0 > 1e-12).mean(), 2 * v["sub"].mean(), (z["Subsampling|1"] > 0).mean(), np.quantile(np.log(ax / v["sub"]), .95))
    for h in HBAR:
        lo, hi = v["lo" + h], v["hi" + h]
        out["LF " + h] = (((lo > 0) | (hi < 0)).mean(), (hi - lo).mean(), ((lo + C_ALT > 0) | (hi + C_ALT < 0)).mean(),
                          math.nan, v["em" + h].mean())
    return {k: tuple(map(float, t)) for k, t in out.items()}


def merge():
    old = {(r["model"], float(r["H"]), int(r["n"]), r["method"]): r for r in csv.DictReader(open(os.path.join(OLD, "E3d_competitors.csv"), encoding="utf-8"))}
    nm = {"SN-LW": "SN_CosCert_LW", "SN-Up": "SN_CosCert_UpperCI", "HI-LW": "HI4_CosCert_LW", "HI-ELW": "HI4_CosCert_ELW", "HI-Up": "HI4_CosCert_UpperCI",
          "ADG-MAC": "ADG_MAC_LW", "Subsampling": "Subsampling_SN", "Naive SN": "Naive_SN_half", "Naive t8": "Naive_HI4_t8"}
    out, same = {}, []
    for n in Q:
        S = {(k, d): design_summary(k, n, d) for k in DES for d in DES[k]}
        for m, o in nm.items():
            for d in MAIN:
                r = old[d[0], d[1], n, o]
                z = np.load(os.path.join(RAW, "run_%d_%s_%s.npz" % ((n,) + d)))
                same += [abs((z[m + "|0"] > 0).mean() - float(r["size_rate"])), abs((z[m + "|1"] > 0).mean() - float(r["power_rate"]))]
        out[str(n)] = dict(designs={"|".join([k, d[0], str(d[1])]): v for (k, d), v in S.items()}, family={})
        for h in HBAR:
            fam = [d for d in DES["grid"] if d[1] <= float(h)]
            F = out[str(n)]["family"][h] = {}
            for m in list(EXPO) + ["Subsampling", "LF " + h]:
                r = np.array([S["grid", d][m][:4] for d in fam])
                if m[:2] == "LF":
                    A = [json.load(open(os.path.join(RAW, "adj_%d_len%d.json" % (n, k)))) for k in range(5)]
                    L = {int(i): v[h] for a in A for i, v in a["length"].items() if h in v}
                    assert len(L) == len(fam)
                    valid = float(np.mean(list(L.values())))
                    infl = valid / float(r[:, 1].mean())
                else:
                    infl = math.exp(r[:, 3].max())            # half-length factor that makes the worst coverage exactly 95%
                    valid = infl * float(r[:, 1].mean())
                w = fam[int(r[:, 0].argmax())]
                F[m] = dict(worst=float(r[:, 0].max()), at=w, length=float(r[:, 1].mean()), inflation=infl, valid_length=valid)
                if m == "Naive t8":                       # the same interval with the cutoff at Hbar for every sample
                    fc, v = splines()[1]["HI|4|0.05"](float(h)) / 2.306004135204166, []
                    for d in fam:
                        v.append(float((np.load(os.path.join(RAW, "grid_%d_%s_%s.npz" % ((n,) + d)))["Naive t8|0"] > math.log(fc)).mean()))
                    F["HI at Hbar"] = dict(worst=max(v), at=fam[int(np.argmax(v))], length=fc * F[m]["length"], inflation=infl / fc, valid_length=valid)
                    print(n, h, "cutoff at Hbar: worst non-coverage %.1f mean length %.2f" % (100 * max(v), fc * F[m]["length"]))
                print(n, h, "%-12s worst non-coverage %5.1f at %s  mean length %6.2f  inflation %5.2f  valid length %6.2f" % (m, 100 * F[m]["worst"], w, F[m]["length"], infl, F[m]["valid_length"]))
    print("archived rates reproduced: max difference", max(same), "of", len(same))
    json.dump(dict(R=REP, c=C_ALT, q=Q, archive_max_diff=max(same), archive_cells=len(same), n=out), open(os.path.join(RES, "E6_benchmark.json"), "w"), indent=0)


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    elif sys.argv[1] == "adjust":
        adjust(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    else:
        {"tests": tests, "intervals": intervals}[sys.argv[1]](sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
