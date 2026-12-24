"""E2: certified critical values of T_H (0 < H < 1) and of the fixed-smoothing statistics, checked against the archive of
the first version.   usage: python e2_tables.py sn <part> <parts> | fixed <part> <parts> | merge"""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from coscert.law import *
from coscert.gram import Gram, ewc_law, hi_law
RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
OLD = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data", "archive_v1")
LEV = ("0.800", "0.900", "0.950", "0.975", "0.980", "0.990")
SN_H = ["%.2f" % (0.05 * i) for i in range(1, 10)] + ["%.2f" % (0.01 * i) for i in range(50, 100)] + ["0.995", "0.999"]
FX_H = ["%.2f" % (0.01 * i) for i in range(1, 100)]
FX = [("HI", m) for m in range(1, 17)] + [("EWC", B) for B in (4, 8, 16, 32)]


def head(H):
    x = float(H)
    return 256 if x < 0.25 else 128 if x < 0.5 else 32


def main():
    cmd, t0 = sys.argv[1], time.perf_counter()
    if cmd == "sn":
        i, n = int(sys.argv[2]), int(sys.argv[3])
        out = {}
        for H in SN_H[i::n]:
            t = time.perf_counter()
            h = head(H)
            S = Bridge(arb(H), h=h, J=max(512, 4 * h if h == 256 else 8 * h))
            tol = 1e-12 if float(H) >= 0.5 else 1e-11
            r, c0 = {}, 3.0
            for p in LEV:
                a = round(1 - float(p), 6)
                while S.sf(arb(c0), tol=1e-6).mid() > a:
                    c0 *= 1.25
                try:
                    r[p] = S.quantile(a, c0, tol=tol)
                except ArithmeticError:
                    r[p] = S.quantile(a, c0, tol=tol, width=1e-6)
                c0 = r[p][1]
            out[H] = dict(q=r, seconds=time.perf_counter() - t, head=h)
        json.dump(out, open(os.path.join(RES, f"E2_sn_{i}.json"), "w"))
    if cmd == "fixed":
        i, n = int(sys.argv[2]), int(sys.argv[3])
        out = {}
        for H in FX_H[i::n]:
            t = time.perf_counter()
            G = Gram(arb(H), 32)
            r = {}
            for k, m in FX:
                S = hi_law(arb(H), m, G) if k == "HI" else ewc_law(arb(H), m, G)
                c0 = 3.0
                for a in (0.10, 0.05, 0.01):
                    lo, q, hi = S.quantile(a, c0)
                    r[f"{k}|{m}|{a:.2f}"] = [math.sqrt(lo) * (1 - 1e-15), math.sqrt(q), math.sqrt(hi) * (1 + 1e-15)]
                    c0 = q * 1.4
            out[H] = dict(cv=r, seconds=time.perf_counter() - t)
        json.dump(out, open(os.path.join(RES, f"E2_fixed_{i}.json"), "w"))
    if cmd == "merge":
        sn, fx = {}, {}
        for f in sorted(os.listdir(RES)):
            if f.startswith("E2_sn_") and f[6].isdigit():
                sn.update(json.load(open(os.path.join(RES, f))))
            if f.startswith("E2_fixed_") and f[9].isdigit():
                fx.update(json.load(open(os.path.join(RES, f))))
        assert sorted(sn) == sorted(SN_H) and sorted(fx) == sorted(FX_H)
        old = json.load(open(os.path.join(OLD, "E2_sn_critical_values.json")))["cells"]
        oldf = json.load(open(os.path.join(OLD, "E3b_fixed_cv_grid.json")))
        n = inside = 0
        for H in old:
            for p in LEV:
                n += 1
                lo, q, hi = sn[H]["q"][p]
                inside += old[H][p]["q_lo"] <= lo and hi <= old[H][p]["q_hi"]
        dev = max(abs(oldf["cv"][k][j] / fx["%.2f" % h]["cv"][k][1] - 1) for k in oldf["cv"] for j, h in enumerate(oldf["H"]))
        w = lambda a, b: max((sn[H]["q"][p][2] / sn[H]["q"][p][0] - 1) / 2 for H in sn if a <= float(H) < b for p in LEV)
        s = dict(n_archived=n, inside_archived_bracket=inside, fixed_values=len(FX_H) * len(FX) * 3, fixed_max_rel_dev_from_archive=dev,
                 half_width_long=w(.5, 1), half_width_025_05=w(.25, .5), half_width_010_025=w(.1, .25), half_width_005=w(.04, .06),
                 fixed_half_width=max((v[2] / v[0] - 1) / 2 for H in fx for v in fx[H]["cv"].values()),
                 seconds_sn_per_H=sorted(sn[H]["seconds"] for H in sn if .5 <= float(H) < .991)[25], cpu_sn=sum(sn[H]["seconds"] for H in sn),
                 cpu_fixed=sum(fx[H]["seconds"] for H in fx))
        json.dump(dict(cells={H: sn[H]["q"] for H in SN_H}, head={H: sn[H]["head"] for H in SN_H}, summary=s), open(os.path.join(RES, "E2_sn_critical_values.json"), "w"), indent=0)
        json.dump(dict(cells={H: fx[H]["cv"] for H in FX_H}), open(os.path.join(RES, "E2_fixed_critical_values.json"), "w"), indent=0)
        print(json.dumps(s, indent=1))
    print(cmd, sys.argv[2:], "%.1fs" % (time.perf_counter() - t0))


main()
