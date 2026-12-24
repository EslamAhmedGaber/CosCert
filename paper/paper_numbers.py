"""Every number printed in the manuscript, computed from results/ and data/archive_v1/ with assertions on each claim in words."""
import csv, glob, json, math, os
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES, OLD = os.path.join(ROOT, "results"), os.path.join(ROOT, "data", "archive_v1")
rd = lambda f: json.load(open(os.path.join(RES, f), encoding="utf-8"))
old = lambda pat: [r for f in sorted(glob.glob(os.path.join(OLD, pat))) for r in csv.DictReader(open(f, encoding="utf-8"))]


def fx(x, d):
    s = f"{x:.{d}f}"
    return "0." + "0" * d if float(s) == 0 and d else s


def sci(x, d=1, mode="near"):
    """x as a.b \\times 10^{e}; mode up/down rounds outward"""
    e = math.floor(math.log10(abs(x)))
    q = Decimal(repr(x)).scaleb(-e).quantize(Decimal(1).scaleb(-d), {"up": ROUND_CEILING, "down": ROUND_FLOOR, "near": ROUND_HALF_EVEN}[mode])
    if q >= 10:
        q, e = (q / 10).quantize(Decimal(1).scaleb(-d)), e + 1
    return rf"{q}\times10^{{{e}}}"


def th(n):
    return str(n) if n < 10000 else f"{n:,}".replace(",", r"\,")


def ball(mid, rad, sig=5):
    """longest decimal with at most sig significant digits (at most 3 decimals) to which both ends of the enclosure round"""
    lo, hi = mid - rad, mid + rad
    for s in range(sig, 0, -1):
        d = max(0, min(3, s - 1 - math.floor(math.log10(abs(mid)))))
        a, b = f"{lo:.{d}f}", f"{hi:.{d}f}"
        if a == b:
            return a
    raise ValueError((mid, rad))


def signed(x, d):
    return ("$-$" if x < 0 else "") + f"{abs(x):.{d}f}"


def lst(v):
    return ", ".join(v[:-1]) + " and " + v[-1]


def build():
    N = {}
    # ---------------------------------------------------------------- uniform certificate
    S = rd("E1_surface_certificate.json")
    L = S["levels"]
    P = list(L)
    assert S["intervals"] == 305 and S["H_range"] == [0.5, 0.999999] and S["nodes"] == 36 and S["head"] == 32 and S["rho"] == 2.0
    assert all(abs(v["winding"]) < 1e-9 for v in L.values())
    b = max(v["bound"] for v in L.values())
    assert all(v["node"] + v["interpolation"] + v["discrepancy"] <= v["bound"] * (1 + 1e-12) for v in L.values())
    N["surf_bound"] = N["surf_bound_abs"] = sci(b, 1, "up")
    N["surf_intervals"] = str(S["intervals"])
    N["arcs_lo"], N["arcs_hi"] = str(min(v["arcs"] for v in L.values())), str(max(v["arcs"] for v in L.values()))
    N["M_lo"], N["M_hi"] = "0.017" if min(v["M"] for v in L.values()) >= .017 else "?", fx(math.ceil(1000 * max(v["M"] for v in L.values())) / 1000, 3)
    N["node_max"], N["interp_max"], N["disc_max"] = (sci(max(v[k] for v in L.values()), 1, "up") for k in ("node", "interpolation", "discrepancy"))
    from importlib import util
    src = open(os.path.join(ROOT, "code", "coscert", "uniform.py"), encoding="utf-8").read()
    KN = eval(src[src.index("KNODES = ") + 9:].split("\n")[0])
    N["Kmin"], N["Kmax"] = str(min(KN.values())), str(max(KN.values()))
    N["surf_head"] = " & ".join(f"${float(p):g}$" for p in P)
    rows = []
    for m in range(9):
        rows.append(f"$a_{{p,{m}}}$ & " + " & ".join("$" + L[p]["coef"][m] + "$" for p in P) + r"\\")
    rows.append(r"\midrule $\varepsilon_p$ & " + " & ".join("$" + sci(L[p]["bound"], 1, "up") + "$" for p in P) + r"\\")
    N["tab_surface"] = "\n".join(rows)
    D = rd("E9_surface.json")
    N["surf_nH"] = str(len(D["H"]))
    N["surf_actual"] = sci(max(abs(d) + r for v in D["dev"].values() for d, r in v), 1, "up")
    assert max(abs(d) + r for v in D["dev"].values() for d, r in v) < b / 50
    # ---------------------------------------------------------------- critical values
    E = rd("E2_sn_critical_values.json")
    C, F, su = E["cells"], rd("E2_fixed_critical_values.json")["cells"], E["summary"]
    assert su["n_archived"] == su["inside_archived_bracket"] == 300 and su["fixed_values"] == sum(len(v) for v in F.values()) == 5940
    q = lambda h, p="0.950": C[h][p][1]
    half = lambda h, p: (C[h][p][2] - C[h][p][0]) / 2 if len(C[h][p]) == 3 else C[h][p][-1]
    N["_cell"] = C["0.50"]["0.950"]
    N["n_sn_H"], N["n_fixed_tex"] = str(len(C)), th(su["fixed_values"])
    for k, h in (("10", "0.10"), ("50", "0.50"), ("90", "0.90"), ("99", "0.99")):
        N["q95_" + k] = ball(q(h), max(q(h) * 2e-5 if k == "10" else q(h) * 1e-9, 0))
    N["ratio_q80"], N["ratio_q99"] = fx(q("0.80") / q("0.50"), 1), fx(q("0.99") / q("0.50"), 0)
    N["hw_hi"], N["hw_mid"], N["hw_05"] = sci(su["half_width_long"], 1, "up"), sci(su["half_width_025_05"], 1, "up"), sci(su["half_width_005"], 1, "up")
    rows = []
    for h in ("0.05", "0.10", "0.20", "0.30", "0.40", "0.50", "0.60", "0.70", "0.75", "0.80", "0.85", "0.90", "0.95", "0.99"):
        c = [ball(C[h][p][1], half(h, p)) for p in ("0.900", "0.950", "0.975", "0.990")]
        f = [ball(F[h][k][1], F[h][k][1] * 2e-10) for k in ("HI|1|0.05", "HI|4|0.05", "HI|16|0.05", "EWC|4|0.05", "EWC|8|0.05", "EWC|32|0.05")]
        rows.append(f"${h}$ & " + " & ".join(c + f) + r"\\")
        if h in ("0.40",):
            rows[-1] += r"\addlinespace"
    N["tab_cv"] = "\n".join(rows)
    ev = rd("E9_eig.json")["ev"]
    N["eig_min90"], N["kap90"] = fx(min(ev["0.9"]), 2), fx(1 / (1 - math.cos(math.pi * .9)), 2)
    assert min(ev["0.9"]) == ev["0.9"][0] and abs(ev["0.9"][-1] - 1) < .01
    Z = rd("E9_size.json")
    for h in ("30", "70", "90"):
        for k in ("SN", "HI1", "HI16"):
            v = 100 * Z["0." + h][k][0]
            N[f"sz_{k}_{h}"] = fx(v, 1 if v > 1 else 2)
    assert min(Z["0.90"][k][0] for k in Z["0.90"]) == Z["0.90"]["HI1"][0] and max(Z["0.90"][k][0] for k in Z["0.90"]) == Z["0.90"]["HI16"][0]
    # ---------------------------------------------------------------- speed and checks
    T = rd("E3_clock.json")
    hs = ("0.50", "0.75", "0.95")
    assert all(T[h]["old_lo"] <= T[h]["new_mid"] <= T[h]["old_hi"] for h in hs)
    ms = [1000 * T[h]["new_eval"] for h in hs]
    ra = [T[h]["old_eval"] / T[h]["new_eval"] for h in hs]
    N["clk_new_ms_lo"], N["clk_new_ms_hi"], N["clk_new_ms_list"] = fx(min(ms), 0), fx(max(ms), 0), lst([fx(x, 0) for x in ms])
    N["clk_ratio_lo"], N["clk_ratio_hi"] = fx(min(ra), 0), fx(max(ra), 0)
    N["clk_old_list"] = lst([fx(T[h]["old_eval"], 2) for h in hs])
    N["clk_tot_new_list"] = lst([fx(T[h]["new_eval"] + T[h]["new_setup"], 2) for h in hs])
    N["clk_tot_old_list"] = lst([fx(T[h]["old_eval"] + T[h]["old_setup"], 2) for h in hs])
    rt = [(T[h]["old_eval"] + T[h]["old_setup"]) / (T[h]["new_eval"] + T[h]["new_setup"]) for h in hs]
    N["clk_rtot_lo"], N["clk_rtot_hi"] = fx(min(rt), 0), fx(max(rt), 0)
    ls = lambda k: r",\ ".join(sci(T[h][k], 1, "up") for h in hs[:2]) + r"\text{ and }" + sci(T[hs[2]][k], 1, "up")
    N["clk_new_wlist"], N["clk_old_wlist"] = ls("new_width"), ls("old_width")
    t = min(T[h]["old_width"] / T[h]["new_width"] for h in hs)
    N["clk_tight_lo"] = str(int(t // 100 * 100))
    N["clk_new_w"] = sci(2 * max(r for x, (d, r) in zip(D["H"], D["dev"]["0.950"])), 1, "up")
    N["half_dev"] = sci(max(abs(a - c) for _, a, c in rd("E3_half.json")), 0, "up")
    W = rd("E9_contour.json")
    N["conv_nodes"] = str(max(min(r[1] for i, r in enumerate(W[h]["conv"]) if all(s[2] < 1e-6 for s in W[h]["conv"][i:])) for h in hs))
    for h in ("0.05", "0.10", "0.20", "0.35", "0.50", "0.65", "0.80", "0.90"):
        z = rd(f"E3_finite_{h}.json")
        e = [abs(p - z["limit"]) for _, p in z["finite"]]
        assert e[-1] < e[0] and e[-1] < 5e-4, (h, e)
    K = rd("E8_finite_check.json")
    N["fin_cells_tex"], N["fin_dev"] = th(K["cells"]), sci(K["max_abs_dev"], 1, "up")
    # ---------------------------------------------------------------- finite samples, known H
    R = [r for r in old("E3_rates_*.csv") if r["cv_label"] == "own_limit" and abs(float(r["alpha"]) - .05) < 1e-9]
    assert len(R) == 4 * 5 * 6 * 15
    sz = lambda r: 100 * float(r["rejection_rate"])
    N["fin_mem"] = fx(math.ceil(100 * max(abs(sz(r) - 5) for r in R if r["model"] in ("fgn", "arfima0"))) / 100, 2)
    N["fin_2000"] = fx(math.ceil(100 * max(abs(sz(r) - 5) for r in R if r["n"] == "2000")) / 100, 2)
    g = lambda m, h, n, p, k: [sz(r) for r in R if r["model"] == m and abs(float(r["H"]) - h) < 1e-9 and r["n"] == n and r["procedure"] == p and r["param"] == k][0]
    N["fin_ar_16"], N["fin_ar_1"], N["fin_ar_sn"] = fx(g("arfima1p", .5, "50", "HI", "16"), 1), fx(g("arfima1p", .5, "50", "HI", "1"), 1), fx(g("arfima1p", .5, "50", "SN", ""), 1)
    rs = json.load(open(os.path.join(OLD, "E6b_rescaled_fixed_0.50_0.99.json")))
    dv = lambda hm: 100 * max(max(abs(v["size_lo"] - .05), abs(v["size_hi"] - .05)) for h, c in rs.items() if float(h) <= hm + 1e-9 for k, v in c.items() if k.endswith("|0.05"))
    N["resc_90"], N["resc_99"] = fx(math.ceil(100 * dv(.9)) / 100, 2), fx(math.ceil(100 * dv(.99)) / 100, 2)
    r8 = json.load(open(os.path.join(OLD, "E6b_rescaled_sn_0.50_0.99.json")))["0.80"]["0.05"]
    N["resc_sn"] = fx(100 * r8["size_lo"], 1)
    assert fx(100 * r8["size_hi"], 1) == N["resc_sn"]
    U = [r for r in old("E3b_plugin_v2_*.csv") if abs(float(r["alpha"]) - .05) < 1e-9 and r["model"] in ("fgn", "arfima0") and float(r["H"]) > .55
         and r["rule"] == ("plugin_exact" if r["procedure"] == "SN" else "plugin_exact_trunc")]
    for n in ("100", "2000"):
        v = [100 * float(r["mc_rate"]) for r in U if r["n"] == n]
        assert len(v) == 2 * 4 * 8
        N[f"plug_{n}_lo"], N[f"plug_{n}_hi"] = fx(min(v), 1), fx(max(v), 1)
    # ---------------------------------------------------------------- unknown memory, limit problem
    I = {(a, h): rd(f"E5_interval_{a}_{h}.json") for a in (12, 24, 48) for h in ("0.9", "0.95", "0.99")}
    N["gap_max"] = fx(math.ceil(10 * max(100 * (v["mean_length"] / v["bound"] - 1) for v in I.values())) / 10, 1)
    N["lf_nc_max"] = fx(math.ceil(1000 * max(max(v["noncoverage"]) for v in I.values())) / 10, 1)
    for h, k in (("0.9", "90"), ("0.95", "95"), ("0.99", "99")):
        v = I[48, h]
        N["price_" + k] = fx(v["mean_length"] / (sum(v["known"]) / len(v["known"])), 1)
    N["empty_max"] = fx(math.ceil(1000 * max(max(v["empty"]) for v in I.values())) / 10, 1)
    e48 = max(max(v["empty"]) for (a_, h), v in I.items() if a_ == 48)
    assert round(e48 * 40000) == 1                           # one empty set in 40 000 samples, as the text says
    assert all(v["draws"] == [1000000, 400000, 40000] and v["mean_length"] >= v["bound"] * (1 - 1e-9) for v in I.values())
    G2 = rd("E5_between_grid.json")
    assert G2["draws"] == 400000 and len(G2["settings"]) == 9 and all(len(v["H"]) == len(I[int(k.split("|")[0]), k.split("|")[1]]["H"]) - 1 for k, v in G2["settings"].items())
    N["btw_max"] = fx(math.ceil(1000 * max(max(v["noncoverage"]) for v in G2["settings"].values())) / 10, 1)
    # ---------------------------------------------------------------- benchmark
    B = rd("E6_benchmark.json")
    assert B["archive_max_diff"] == 0.0
    N["arch_cells"] = str(B["archive_cells"])
    PL = ("SN-LW", "SN-ELW", "SN-Up", "HI-LW", "HI-ELW", "HI-Up", "ADG-MAC")
    fam = {}
    for n in ("100", "500"):
        for h, k in (("0.9", "90"), ("0.95", "95"), ("0.99", "99")):
            v = B["n"][n]["family"][h]
            for m, r in v.items():
                m = {"HI at Hbar": "HB", "LF " + h: "LF"}.get(m, m)
                fam[n, k, m] = r
                N[f"w{n}_{k}_{m}"], N[f"l{n}_{k}_{m}"], N[f"v{n}_{k}_{m}"] = fx(100 * r["worst"], 1), fx(r["length"], 2), fx(r["valid_length"], 2)
    w = [100 * fam["100", "90", m]["worst"] for m in PL]
    N["plugmiss100_lo"], N["plugmiss100_hi"] = fx(min(w), 1), fx(max(w), 1)
    a = [fam["100", "90", m]["valid_length"] / fam["100", "90", "LF"]["valid_length"] for m in PL]
    N["adjratio100_lo"], N["adjratio100_hi"] = fx(min(a), 1), fx(max(a), 1)
    best = min((r["valid_length"], m) for (n, k, m), r in fam.items() if (n, k) == ("500", "90") and m != "LF")
    N["_best500"] = best[1]
    N["adv500_90"] = fx(math.floor(100 * (1 - fam["500", "90", "LF"]["valid_length"] / best[0])), 0)
    for k in ("90", "95"):
        N["hb500_" + k] = fx(100 * (fam["500", k, "HB"]["length"] / fam["500", k, "LF"]["length"] - 1), 0)
    lf = [100 * r["worst"] for (n, k, m), r in fam.items() if m == "LF"]
    N["fam_lo"], N["fam_hi"] = fx(min(lf), 1), fx(max(lf), 1)
    assert fam["500", "95", "HI-Up"]["valid_length"] < fam["500", "95", "LF"]["valid_length"] and fam["500", "99", "HI-Up"]["valid_length"] < fam["500", "99", "LF"]["valid_length"]
    for n in ("100", "500"):
        Q = {k: v for k, v in B["n"][n]["designs"].items() if k.startswith("rob")}
        assert len(Q) == 18, len(Q)
        for m in ("HI-Up", "ADG-MAC", "HI-LW"):
            N[f"rob_{m}_{n}"] = fx(100 * max(v[m][0] for v in Q.values()), 1)
        N[f"rob_LF_{n}"] = fx(100 * max(v["LF " + h][0] for k, v in Q.items() for h in ("0.9", "0.95", "0.99") if float(k.split("|")[2]) <= float(h)), 1)
        N["_robat" + n] = [max(Q, key=lambda k: Q[k][m][0]) for m in ("HI-Up", "ADG-MAC", "LF 0.99")]
    N["rob_LF_max"] = max(N["rob_LF_100"], N["rob_LF_500"], key=float)
    G = B["n"]["100"]["designs"]["run|fgn|0.5"]
    N["l100_fgn50_LF"], N["l100_fgn50_HI-LW"] = fx(G["LF 0.9"][1], 1), fx(G["HI-LW"][1], 1)
    assert G["HI-LW"][0] < .05
    rows = []
    for m, name in (("LF", r"\textbf{LF interval}"), ("HB", r"$\tau_{n,4}$, cutoff at $\bar H$"), ("HI-Up", r"$\tau_{n,4}$, Upper"), ("SN-Up", r"$T_n$, Upper"), ("HI-ELW", r"$\tau_{n,4}$, ELW"), ("HI-LW", r"$\tau_{n,4}$, LW"),
                    ("ADG-MAC", "MAC"), ("Subsampling", "subsampling, $T_n$"), ("Naive t8", r"$\tau_{n,4}$, short memory")):
        rows.append(name + " & " + " & ".join(f"{N[f'w{n}_{k}_{m}']} & {fx(fam[n, k, m]['length'], 1)} & {fx(fam[n, k, m]['valid_length'], 1)}" for n in ("100", "500") for k in ("90", "95")) + r"\\")
        if m == "HB":
            rows[-1] += r"\addlinespace"
    N["tab_unknown"] = "\n".join(rows)
    # ---------------------------------------------------------------- power
    for k, h in (("50", "0.50"), ("75", "0.75"), ("90", "0.90"), ("99", "0.99")):
        m, r = rd(f"E4_power_{h}.json")["power"]["2.8"][:2]
        N["pw_" + k] = ball(m, r, 4)
        assert r < 1e-8
    pw = {(r["H"][:4].ljust(4, "0"), r["procedure"], r["param"]): float(r["power"]) for r in old("E7_power_H*.csv") if abs(float(r["c"]) - 2.8) < 1e-9}
    for m in ("4", "16"):
        N[f"pwHI{m}_50"], N[f"pwHI{m}_90"] = fx(pw["0.50", "HI", m], 2), fx(pw["0.90", "HI", m], 2)
    d8 = max(abs(pw[h, "EWC", "8"] - pw[h, "HI", "4"]) for h, p, m in pw if p == "EWC" and m == "8")
    N["ewc_hi"] = fx(math.ceil(1000 * d8) / 1000, 3)
    N["sp_s4"], N["sp_ssn"] = fx(g("arfima1p", .7, "100", "HI", "4"), 1), fx(g("arfima1p", .7, "100", "SN", ""), 1)
    N["sp_p4"], N["sp_psn"] = fx(pw["0.70", "HI", "4"], 2), fx(rd("E4_power_0.70.json")["power"]["2.8"][0], 2)
    # ---------------------------------------------------------------- applications
    V = {k: rd(f"E7_{k}.json") for k in ("nile", "nbs")}
    A = V["nile"]
    wd = lambda c: c[1] - c[0]
    ci = lambda c, d: rf"$[{c[0]:.{d}f},\,{c[1]:.{d}f}]$"
    assert A["n"] == 663 and V["nbs"]["n"] == 289
    N["nile_mean"], N["nile_H"], N["nile_Helw"], N["nile_Hup"], N["nile_se"] = fx(A["mean"], 1), fx(A["H_lw"], 3), fx(A["H_elw"], 3), fx(A["H_up"], 3), fx(A["se_H"], 3)
    r = [wd(t["lw"]["ci"]) / wd(t["half"]["ci"]) for t in A["tests"].values()]
    N["nile_ratio_lo"], N["nile_ratio_hi"] = fx(min(r), 1), fx(max(r), 1)
    ms_ = [100 * t["half"]["miss"] for t in A["tests"].values()]
    N["nile_miss_lo"], N["nile_miss_hi"], N["nile_cov_low"] = fx(min(ms_), 1), fx(max(ms_), 1), fx(100 - max(ms_), 1)
    for h, k in (("0.9", "90"), ("0.95", "95"), ("0.99", "99")):
        N["nile_lf" + k] = ci(A["lf"][h], 1)
    N["nile_lf_vs_hi4"] = fx(100 * (1 - wd(A["lf"]["0.9"]) / wd(A["tests"]["HI4"]["lw"]["ci"])), 0)
    assert all(fx(100 * t["lw"]["miss"], 2) in ("5.00",) for t in A["tests"].values())
    B2 = V["nbs"]
    N["nbs_H"], N["nbs_se"], N["nbs_miss"] = fx(B2["H_lw"], 3), fx(B2["se_H"], 3), fx(100 * B2["tests"]["HI4"]["half"]["miss"], 1)
    wl = [wd(c) for c in B2["lf"].values()]
    hw = wd(B2["tests"]["HI4"]["lw"]["ci"])
    N["nbs_lf_wlo"], N["nbs_lf_whi"], N["nbs_hi4_w"], N["nbs_vs_hi4"] = fx(min(wl), 3), fx(max(wl), 3), fx(hw, 3), fx(math.floor(100 * (1 - max(wl) / hw)), 0)
    rows = []
    for k, name in (("SN", "$T_n$"), ("HI4", r"$\tau_{n,4}$"), ("EWC8", "$t_{n,8}$")):
        for src, lab in (("half", r"$H=\frac12$"), ("lw", r"$\hat H$")):
            c = []
            for s, d in (("nile", 1), ("nbs", 4)):
                t = V[s]["tests"][k][src]
                c += [ball(t["cv"], t["cv"] * t["rel_halfwidth"] + 1e-12), ci(t["ci"], d).replace("-", "{-}") if d == 4 else ci(t["ci"], d), fx(100 * t["miss"], 1)]
            rows.append((name + ", " + lab, c))
    rows = [r for r in rows if "frac" in r[0]] + [r for r in rows if "frac" not in r[0]]
    out = [a + " & " + " & ".join(c) + r"\\" + (r"\addlinespace" if i in (2, 5) else "") for i, (a, c) in enumerate(rows)]
    for name, f in (("MAC", lambda v: v["mac"]), ("subsampling, $T_n$", lambda v: v["subsampling"])) + tuple((rf"\textbf{{LF}}, $\bar H={h}$", (lambda h: lambda v: v["lf"][h])(h)) for h in ("0.9", "0.95", "0.99")):
        out.append(name + " & & " + ci(f(A), 1) + " & & & " + ci(f(B2), 4).replace("-", "{-}") + r" & \\")
    N["tab_empirical"] = "\n".join(out)
    # ---------------------------------------------------------------- audit
    X = []
    seen = set()
    for r in old("E4_audit_half.csv"):
        if r["source"] == "KPSS1990wp":
            continue                                         # working-paper values, identical to those of the article
        X.append((dict(Lobato2001="Lob01", AP1997="AP97", KV2002wp="KV02", KPSS1992="KPSS92")[r["source"]], .5, float(r["dev_pp"]), float(r["mc_se_pp"]) if r["mc_se_pp"] else None))
    for r in rd("E4_audit_hi.json"):
        X.append(("HI17", float(r["H"]), r["dev_pp"], r["mc_se_pp"]))
    for r in rd("E4_audit_sn.json"):
        X.append(("MP09", float(r["H"]), r["dev_pp"], r["mc_se_pp"]))
        assert r["rad"] < 1e-5
    assert len(X) == 233
    ok = lambda x: abs(x[2]) < 2e-3 if x[3] is None else abs(x[2]) <= 3 * x[3]
    N["aud_ok"] = str(sum(map(ok, X)))
    N["aud_worst"] = fx(max(abs(x[2]) for x in X if x[0] == "MP09"), 1)
    hp = [5 + x[2] for x in X if x[0] == "HI17" and x[1] >= .5]
    assert len(hp) == 96 and all(abs(x[2]) <= 2 * x[3] for x in X if x[0] == "HI17" and x[1] >= .5)
    N["hi_pos_lo"], N["hi_pos_hi"] = fx(min(hp), 2), fx(max(hp), 2)
    hn = [x for x in X if x[0] == "HI17" and x[1] < .5]
    assert sum(not ok(x) for x in hn) == 28 == sum(not ok(x) for x in hn if x[1] < .15)
    N["hi_neg_hi"] = fx(5 + max(x[2] for x in hn), 1)
    ne = [r for r in old("E4_audit_hi_neg_design.csv") if r["n"] == "10000"]
    bad = {(round(x["H"], 2) if isinstance(x["H"], float) else round(float(x["H"]), 2), x["m"]) for x in rd("E4_audit_hi.json") if abs(x["dev_pp"]) > 3 * x["mc_se_pp"]}
    zz = {(round(float(r["H"]), 2), int(r["m"])): float(r["z_arfima0"]) for r in ne}
    N["_hi_design_max_z"] = max(abs(zz[k]) for k in bad)
    m1 = [x for x in X if x[0] == "MP09"]
    N["mp01_lo"], N["mp01_hi"] = fx(min(-x[2] for x in m1 if x[1] == .1), 2), fx(max(-x[2] for x in m1 if x[1] == .1), 2)
    m3 = [r for r in rd("E4_audit_sn.json") if r["H"] == "0.30"]
    N["mp03"] = "$" + "$, $".join(fx(100 * r["size"], 2) for r in m3[:3]) + "$ and $" + fx(100 * m3[3]["size"], 2) + "$"
    N["mp03_se"] = fx(max(-r["dev_pp"] / r["mc_se_pp"] for r in m3), 0)
    assert all(x[2] > 0 for x in m1 if x[1] >= .6) and sum(x[1] >= .6 for x in m1) == 16 and all(ok(x) for x in m1 if x[1] >= .5 or x[1] in (.2, .4)) and sum(not ok(x) for x in m1) == 8
    rows = []
    for name, lab, sel in ((r"\citet{Lob01}", r"$H=\frac12$", lambda x: x[0] == "Lob01"), (r"\citet{AP97}", r"$H=\frac12$", lambda x: x[0] == "AP97"), (r"\citet{KV02}", r"$H=\frac12$", lambda x: x[0] == "KV02"),
                           (r"\citet{KPSS92}", r"$H=\frac12$", lambda x: x[0] == "KPSS92"), (r"\citet{HI17}", r"$0.5\le H\le0.99$", lambda x: x[0] == "HI17" and x[1] >= .5),
                           ("", r"$0.2\le H\le0.4$", lambda x: x[0] == "HI17" and .15 < x[1] < .5), ("", r"$H=0.01,0.1$", lambda x: x[0] == "HI17" and x[1] < .15),
                           (r"\citet{MP09}", r"$0.5\le H\le0.9$", lambda x: x[0] == "MP09" and x[1] >= .5), ("", r"$H=0.2,0.4$", lambda x: x[0] == "MP09" and x[1] in (.2, .4)),
                           ("", r"$H=0.1$", lambda x: x[0] == "MP09" and x[1] == .1), ("", r"$H=0.3$", lambda x: x[0] == "MP09" and x[1] == .3)):
        v = [x for x in X if sel(x)]
        k = sum(map(ok, v))
        lo, hi = min(x[2] for x in v), max(x[2] for x in v)
        rng = f"{signed(lo, 2)} to {signed(hi, 2)}" if max(-lo, hi) > .005 else f"within {math.ceil(1e3 * max(-lo, hi)) / 1e3:.3f}"
        rows.append(f"{name} & {lab} & {len(v)} & {rng} & {k} & {len(v) - k}" + r"\\")
    rows.append(rf"\midrule all & & 233 & & {N['aud_ok']} & {233 - int(N['aud_ok'])}\\")
    N["tab_audit"] = "\n".join(rows)
    return N


if __name__ == "__main__":
    N = build()
    for k, v in N.items():
        print(k, "=", v if len(str(v)) < 200 else str(v)[:900])
