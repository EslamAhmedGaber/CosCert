"""E4: certified local power of the 5% T_H test, and the audit of published critical values re-run with the certified laws.
usage: python e4_power_audit.py power <H> ... | sn | hi | merge"""
import csv, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from coscert.law import *
from coscert.gram import Gram, hi_law, ewc_law
ROOT = os.path.dirname(os.path.dirname(HERE))
RES, OLD = os.path.join(ROOT, "results"), os.path.join(ROOT, "data", "archive_v1")
DEL = ("0.5", "1", "1.5", "2", "2.5", "2.8", "3", "3.5", "4", "5", "6")
PH = ("0.10", "0.30", "0.50", "0.60", "0.70", "0.75", "0.80", "0.90", "0.99")


def rd(f):
    return list(csv.DictReader(open(os.path.join(OLD, f), encoding="utf-8")))


def verdict(dev, se, a):
    """the rule of the first version: 3 Monte Carlo standard errors; then 0.1 percentage points at the 5% level"""
    if se and abs(dev) > 3 * se:
        return "beyond 3 MC s.e."
    return "deviates > 0.1 pp" if abs(dev) > 0.1 and abs(a - 0.05) < 1e-12 else "accurate"


def main():
    cmd, t0 = sys.argv[1], time.perf_counter()
    if cmd == "power":
        Q = json.load(open(os.path.join(RES, "E2_sn_critical_values.json")))["cells"]
        for H in sys.argv[2:]:
            q = Q[H]["0.950"][1]
            S = Bridge(arb(H), h=64 if float(H) >= .5 else 256, J=512 if float(H) >= .5 else 1024)
            r = {}
            for d in DEL:
                p = S.sf(arb(q), delta=arb(d))
                r[d] = [float(p.mid()), float(p.rad())]
            json.dump(dict(H=H, c=q, power=r), open(os.path.join(RES, f"E4_power_{H}.json"), "w"))
            print(H, {d: "%.6f(%.0e)" % tuple(v) for d, v in r.items()}, flush=True)
    if cmd == "sn":
        rows, S = [], {}
        for f in ("E4_audit_mp.csv", "E4_audit_mp_neg.csv"):
            for r in rd(f):
                H, v, a = "%.2f" % float(r["H"]), arb(r["published"]), float(r["alpha"])
                if H not in S:
                    x = float(H)
                    S[H] = Bridge(arb(H), h=256 if x < .25 else 128 if x < .5 else 32, J=1024 if x < .25 else 512 if x >= .5 else 1024)
                p = S[H].sf(2 * v * v) / 2
                q = S[H].quantile(2 * a, 2 * float(r["exact_cv"]) ** 2, tol=1e-11)
                dev = 100 * (float(p.mid()) - a)
                rows.append(dict(id=r["ledger_id"], H=H, alpha=a, published=r["published"], exact=math.sqrt(q[1] / 2), size=float(p.mid()), rad=float(p.rad()),
                                 dev_pp=dev, mc_se_pp=float(r["mc_se_pp"]), design_dev_pp=float(r["disc_dev_pp"]), old_size=float(r["true_size"]),
                                 old_verdict=r["verdict"], verdict=verdict(dev, float(r["mc_se_pp"]), a)))
        json.dump(rows, open(os.path.join(RES, "E4_audit_sn.json"), "w"), indent=0)
        for r in rows:
            print(r["id"], r["H"], r["alpha"], r["published"], "%.6f" % r["exact"], "size %.6f(%.0e) dev %.3f design %.3f se %.3f" % (r["size"], r["rad"], r["dev_pp"], r["design_dev_pp"], r["mc_se_pp"]), r["verdict"], "| old:", r["old_verdict"][:22])
    if cmd == "hi":
        rows, G = [], {}
        for f in ("E4_audit_hi.csv", "E4_audit_hi_neg.csv"):
            for r in rd(f):
                H, m, a = "%.2f" % float(r["H"]), int(r["m"]), float(r["alpha"])
                G.setdefault(H, Gram(arb(H), 32))
                p = hi_law(arb(H), m, G[H]).sf(arb(r["published"]) ** 2)
                dev = 100 * (float(p.mid()) - a)
                rows.append(dict(id=r["ledger_id"], H=H, m=m, alpha=a, published=r["published"], size=float(p.mid()), rad=float(p.rad()), dev_pp=dev,
                                 mc_se_pp=float(r["mc_se_pp"]), old_size=float(r["true_size"]), old_verdict=r["verdict"], verdict=verdict(dev, float(r["mc_se_pp"]), a)))
        json.dump(rows, open(os.path.join(RES, "E4_audit_hi.json"), "w"), indent=0)
        print(len(rows), "max |new-old size|", max(abs(r["size"] - r["old_size"]) for r in rows), "max rad", max(r["rad"] for r in rows))
    print(cmd, "%.1fs" % (time.perf_counter() - t0))


main()
