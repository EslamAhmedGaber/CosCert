"""Every table and number of the Supplementary Material, computed from results/ and data/, with assertions."""
import csv, glob, json, math, os
from scipy import stats
from paper_numbers import OLD, RES, ROOT, ball, fx, lst, old, rd, sci, signed, th, build as main_numbers

MODELS = (("fgn", "fGn"), ("arfima0", r"ARFIMA$(0,d,0)$"), ("arfima1p", r"ARFIMA$(1,d,0)$, $\phi=0.5$"), ("arfima1m", r"ARFIMA$(1,d,0)$, $\phi=-0.5$"))
TESTS = (("SN", ""), ("HI", "1"), ("HI", "4"), ("HI", "16"), ("EWC", "8"))
ttid = lambda s: r"\texttt{" + s.replace("_", r"\_") + "}"


def build():
    N = {k: v for k, v in main_numbers().items() if not k.startswith("_")}
    # ---------------------------------------------------------------- critical values
    E = rd("E2_sn_critical_values.json")
    C, F, su = E["cells"], rd("E2_fixed_critical_values.json")["cells"], E["summary"]
    half = lambda c: (c[2] - c[0]) / 2 if len(c) == 3 else c[-1]
    P = ("0.800", "0.900", "0.950", "0.975", "0.980", "0.990")
    N["tab_sn"] = "\n".join(f"${h}$ & " + " & ".join(ball(c[p][1], half(c[p]), 7) for p in P) + r"\\" for h, c in C.items())
    assert len(C) == 61 and list(C)[0] == "0.05" and list(C)[-1] == "0.999"
    K = ("HI|1", "HI|2", "HI|4", "HI|8", "HI|16", "EWC|4", "EWC|8", "EWC|16", "EWC|32")
    hs = ["0.01"] + [f"{.05 * i:.2f}" for i in range(1, 20)] + ["0.99"]
    N["tab_fixed"] = "\n".join(f"${h}$ & " + " & ".join(ball(F[h][k + "|0.05"][1], F[h][k + "|0.05"][1] * 2e-10, 5) for k in K) + r"\\" for h in hs)
    assert len(F) == 99
    N["fixed_dev"], N["fixed_hw"] = sci(su["fixed_max_rel_dev_from_archive"], 1, "up"), sci(su["fixed_half_width"], 1, "up")
    d = 0.
    for k, v in F["0.50"].items():
        s, m, a = k.split("|")
        t = stats.t.ppf(1 - float(a) / 2, 2 * int(m) if s == "HI" else int(m))
        d = max(d, float(abs(v[1] / t - 1)))
    assert d < 1e-9
    N["t_dev"], N["t_n"] = sci(d, 0, "up"), str(len(F["0.50"]))
    # ---------------------------------------------------------------- unknown memory: the nine settings
    rows = []
    for a in (12, 24, 48):
        for h in ("0.9", "0.95", "0.99"):
            v = rd(f"E5_interval_{a}_{h}.json")
            assert v["draws"] == [1000000, 400000, 40000]
            assert v["mean_length"] >= v["bound"] * (1 - 1e-9), (a, h)
            i = max(range(len(v["H"])), key=lambda j: v["noncoverage"][j])
            j = max(range(len(v["H"])), key=lambda j: v["weight"][j])
            rows.append(f"{a if h == '0.9' else ''} & ${h}$ & {fx(100 * v['noncoverage'][i], 2)} & {fx(v['mean_length'], 2)} & {fx(v['bound'], 2)} & {fx(100 * (v['mean_length'] / v['bound'] - 1), 1)} & {fx(sum(v['known']) / len(v['known']), 2)} & {fx(100 * max(v['empty']), 1)} & {fx(v['weight'][j], 2)}, $H={v['H'][j]:g}$" + r"\\" + (r"\addlinespace" if h == "0.99" and a < 48 else ""))
    N["tab_nine"] = "\n".join(rows)
    B = rd("E6_benchmark.json")
    rows = []
    for m, name in (("LF 0.99", r"\textbf{LF interval}"), ("HI at Hbar", r"$\tau_{n,4}$, cutoff at $\bar H$"), ("HI-Up", r"$\tau_{n,4}$, Upper"), ("SN-Up", r"$T_n$, Upper"), ("HI-ELW", r"$\tau_{n,4}$, ELW"), ("HI-LW", r"$\tau_{n,4}$, LW"), ("SN-ELW", r"$T_n$, ELW"), ("SN-LW", r"$T_n$, LW"),
                    ("ADG-MAC", "MAC"), ("Subsampling", "subsampling, $T_n$"), ("Naive t8", r"$\tau_{n,4}$, short memory"), ("Naive SN", r"$T_n$, short memory")):
        r = [B["n"][n]["family"]["0.99"][m] for n in ("100", "500")]
        rows.append(name + " & " + " & ".join(f"{fx(100 * x['worst'], 1)} & {fx(x['length'], 1)} & {fx(x['valid_length'], 1)}" for x in r) + r"\\" + (r"\addlinespace" if m == "HI at Hbar" else ""))
    N["tab_99"] = "\n".join(rows)
    lab = {"fgn": "fGn", "fgn_t5": r"fGn covariance, $t_5$ innovations", "ar.35": r"AR, $\phi=0.35$", "ar.7": r"AR, $\phi=0.7$", "ar-.7": r"AR, $\phi=-0.7$", "ma.5": r"MA, $\theta=0.5$", "ma-.5": r"MA, $\theta=-0.5$"}
    rows, last = [], None
    ks = [k for k in B["n"]["100"]["designs"] if k.startswith("rob")]
    assert len(ks) == 18
    for k in sorted(ks, key=lambda k: (list(lab).index(k.split("|")[1]), float(k.split("|")[2]))):
        _, m, h = k.split("|")
        c = []
        for n in ("100", "500"):
            v = B["n"][n]["designs"][k]
            c += [fx(100 * v[x][0], 1) for x in ("LF 0.9", "LF 0.95", "LF 0.99", "HI-Up", "HI-LW", "ADG-MAC", "Subsampling")]
        rows.append(f"{lab[m] if m != last else ''} & ${float(h):g}$ & " + " & ".join(c) + r"\\")
        last = m
    N["tab_rob"] = "\n".join(rows)
    # ---------------------------------------------------------------- finite samples
    R = {(r["model"], f"{float(r['H']):.1f}", r["n"], r["procedure"], r["param"]): 100 * float(r["rejection_rate"]) for r in old("E3_rates_*.csv") if r["cv_label"] == "own_limit" and abs(float(r["alpha"]) - .05) < 1e-9}
    U = {(r["model"], f"{float(r['H']):.1f}", r["n"], r["procedure"], r["param"]): 100 * float(r["mc_rate"]) for r in old("E3b_plugin_v2_*.csv") if abs(float(r["alpha"]) - .05) < 1e-9 and r["rule"] == ("plugin_exact" if r["procedure"] == "SN" else "plugin_exact_trunc")}
    rows = []
    for m, name in MODELS:
        rows.append(r"\multicolumn{12}{@{}l}{\emph{" + name + r"}}\\")
        for h in ("0.5", "0.7", "0.9"):
            for n in ("50", "100", "500", "2000"):
                a = [fx(R[(m, h, n) + t], 1) for t in TESTS]
                b = [fx(U[(m, h, n) + t], 1) if (m, h, n) + t in U else "--" for t in TESTS]
                rows.append(f"{'$' + h + '$' if n == '50' else ''} & {n} & " + " & ".join(a + b) + r"\\")
        rows[-1] += r"\addlinespace" if m != "arfima1m" else ""
    N["tab_size"] = "\n".join(rows)
    W = {}
    for g in ("0.50", "0.65", "0.80"):
        for r in old(f"E3b_plugin_bw{g}_*.csv") if g != "0.65" else old("E3b_plugin_v2_*.csv"):
            if abs(float(r["alpha"]) - .05) < 1e-9 and r["rule"] == ("plugin_exact" if r["procedure"] == "SN" else "plugin_exact_trunc"):
                W[g, r["model"], f"{float(r['H']):.1f}", r["n"], r["procedure"], r["param"]] = 100 * float(r["mc_rate"])
    rows = []
    for m, name in MODELS[:2]:
        for (p, k), t in ((("SN", ""), "$T_n$"), (("HI", "4"), r"$\tau_{n,4}$"), (("HI", "16"), r"$\tau_{n,16}$")):
            for g in ("0.50", "0.65", "0.80"):
                rows.append(f"{name if p + g == 'SN0.50' else ''} & {t if g == '0.50' else ''} & ${g}$ & " + " & ".join(fx(W[g, m, h, n, p, k], 1) for h in ("0.7", "0.9") for n in ("100", "500", "2000")) + r"\\")
        rows[-1] += r"\addlinespace" if m == "fgn" else ""
    N["tab_bw"] = "\n".join(rows)
    # ---------------------------------------------------------------- audit ledger
    rows, nled = [], 0
    src = dict(Lobato2001=r"\citet{Lob01}", AP1997=r"\citet{AP97}", KV2002wp=r"\citet{KV02}", KPSS1992=r"\citet{KPSS92}")
    last = None
    for r in old("E4_audit_half.csv"):
        if r["source"] not in src:
            continue
        z = float(r["dev_pp"]) / float(r["mc_se_pp"]) if r["mc_se_pp"] else None
        rows.append(f"{src[r['source']] if r['source'] != last else ''} & {ttid(r['ledger_id'])} & {float(r['alpha']):g} & {r['published']} & {float(r['exact_cv']):.6g} & {fx(100 * float(r['true_size']), 3)} & {signed(z, 2) if z is not None else '--'}" + r"\\")
        last = r["source"]
        nled += 1
    N["tab_ledger_half"] = "\n".join(rows)
    assert nled == 21
    ds = {(round(float(r["H"]), 2), int(r["m"])): (100 * float(r["size_arfima0"]), float(r["z_arfima0"])) for r in old("E4_audit_hi_neg_design.csv") if r["n"] == "10000"}
    hi = sorted(rd("E4_audit_hi.json"), key=lambda r: (float(r["H"]), r["m"]))
    hd = {(r["H"], r["m"]): r for r in hi}
    lo_, up_ = ("0.01", "0.10", "0.20", "0.30", "0.40"), ("0.50", "0.60", "0.70", "0.80", "0.90", "0.99")
    pub = lambda h, m: hd[h, m]["published"]
    bold = lambda h, m: (lambda t: r"\textbf{" + t + "}" if abs(hd[h, m]["dev_pp"]) > 3 * hd[h, m]["mc_se_pp"] else t)(fx(100 * hd[h, m]["size"], 2))
    N["tab_hi_lo"] = "\n".join(f"{m} & " + " & ".join(f"{pub(h, m)} & {bold(h, m)} & {fx(ds[round(float(h), 2), m][0], 2)}" for h in lo_) + r"\\" for m in range(1, 17))
    N["tab_hi_up"] = "\n".join(f"{m} & " + " & ".join(f"{pub(h, m)} & {bold(h, m)}" for h in up_) + r"\\" for m in range(1, 17))
    assert set(hd) == {(h, m) for h in lo_ + up_ for m in range(1, 17)} and "textbf" not in N["tab_hi_up"]
    N["hi_se"] = fx(hi[0]["mc_se_pp"], 2)
    assert len(hi) == 176 and all((float(r["H"]) < .5) == ((round(float(r["H"]), 2), r["m"]) in ds) for r in hi)
    bad = [(round(float(r["H"]), 2), r["m"]) for r in hi if abs(r["dev_pp"]) > 3 * r["mc_se_pp"]]
    assert len(bad) == 28 and max(abs(ds[k][1]) for k in bad) < 2.1
    N["hi_design_z"] = fx(max(abs(ds[k][1]) for k in bad), 2)
    mp = sorted(rd("E4_audit_sn.json"), key=lambda r: (float(r["H"]), -r["alpha"]))
    rows = [f"${r['H'] if i % 4 == 0 else ''}$ & ".replace("$$", "") + f"{r['alpha']:g} & {float(r['published']):.4f} & {r['exact']:.4f} & {fx(100 * r['size'], 3)} & {signed(r['dev_pp'] / r['mc_se_pp'], 2)} & {signed(r['design_dev_pp'] / r['mc_se_pp'], 2)}" + r"\\" + (r"\addlinespace" if i % 4 == 3 and i < 35 else "") for i, r in enumerate(mp)]
    N["tab_ledger_mp"] = "\n".join(rows)
    assert len(mp) == 36 and nled + 176 + 36 == 233
    N["mp_design_gap"] = fx(math.ceil(100 * max(abs(r["dev_pp"] - r["design_dev_pp"]) / r["mc_se_pp"] for r in mp)) / 100, 2)
    N["n_led_cv"] = str(len(list(csv.DictReader(open(os.path.join(ROOT, "data", "ledger_critical_values.csv"), encoding="utf-8")))))
    N["n_led_rr"] = str(len(list(csv.DictReader(open(os.path.join(ROOT, "data", "ledger_rejection_rates.csv"), encoding="utf-8")))))
    # ---------------------------------------------------------------- the two routes
    T = rd("E3_clock.json")
    rows = []
    for h in ("0.50", "0.75", "0.95"):
        t = T[h]
        assert t["old_lo"] <= t["new_mid"] - t["new_width"] / 2 and t["new_mid"] + t["new_width"] / 2 <= t["old_hi"]
        rows.append(f"${h}$ & {t['c']:g} & {fx(t['old_setup'], 2)} & {fx(t['old_eval'], 3)} & ${sci(t['old_width'], 1, 'up')}$ & {fx(t['new_setup'], 2)} & {fx(t['new_eval'], 3)} & ${sci(t['new_width'], 1, 'up')}$ & {fx(t['old_eval'] / t['new_eval'], 1)}" + r"\\")
    N["tab_routes"] = "\n".join(rows)
    # ---------------------------------------------------------------- checks
    z = [abs(float(r["z"])) for r in old("E3c_hi2017_table2.csv")]
    N["hi2_n"], N["hi2_z"] = str(len(z)), fx(max(z), 2)
    V = old("E3b_validate_*.csv")
    N["_vkeys"] = list(V[0])
    lo, hi_, ex = [k for k in V[0] if k.endswith("ci99_lo")][0], [k for k in V[0] if k.endswith("ci99_hi")][0], [k for k in V[0] if k.startswith("exact")][0]
    ins = sum(float(r[lo]) <= float(r[ex]) <= float(r[hi_]) for r in V)
    N["val_in"], N["val_n"] = str(ins), str(len(V))
    return N


if __name__ == "__main__":
    N = build()
    for k, v in N.items():
        if k.startswith(("tab_", "t_", "hi2", "val", "_v", "mp_d", "n_led", "fixed", "hi_d")):
            print("---", k); print(v if len(str(v)) < 700 else str(v)[:700])
