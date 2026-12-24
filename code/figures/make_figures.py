"""Rebuild the data figures of the paper from results/ and data/archive_v1/.   usage: python make_figures.py <outdir> [name ...]
Every number drawn is read from a result file. The published layout uses the authors' library sps; without it plainstyle.py draws the same data."""
import csv, glob, json, math, os, sys
import numpy as np
try:
    from sps import StudioFigure, annotate, TOKENS as T                # layout library of the authors, not distributed
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from plainstyle import StudioFigure, annotate, TOKENS as T         # same data and colours, plain matplotlib
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES, OLD = os.path.join(ROOT, "results"), os.path.join(ROOT, "data", "archive_v1")
BLUE, ORANGE, GREEN, PURPLE, SKY, RED, GREY, INK = (T.stroke(c) for c in ("blue", "orange", "green", "purple", "sky", "vermillion", "neutral", "ink"))
LW = T.line("normal") * 1.5
BAND = T.tint("neutral", 12)
dark = lambda c, bg: T.stroke(c, on=bg)                    # 3:1 against a tinted background


def key_inside(ax, **kw):
    ax.legend(frameon=False, fontsize=T.fs("legend"), handlelength=1.6, columnspacing=1.2, labelspacing=.35, borderaxespad=.2, **kw)


def neg(x):
    return f"{x:g}".replace("-", "$-$")


def rd(f):
    return json.load(open(os.path.join(RES, f)))


def rows(f):
    return list(csv.DictReader(open(os.path.join(OLD, f), encoding="utf-8")))


def logticks(ax, axis, ticks, labels=None):
    a = getattr(ax, axis + "axis")
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(lambda v, p: (labels or [f"{t:g}" for t in ticks])[int(np.argmin(np.abs(np.array(ticks) - v)))]))
    a.set_minor_formatter(NullFormatter())


DASH = {"SN": "-", "HI1": (0, (5, 1.6)), "HI4": (0, (5, 1.4, 1, 1.4)), "HI16": (0, (1.2, 1.1))}         # second cue next to colour


def critical(out):
    sf = StudioFigure(preset="elsarticle-3p", height_mm=62)
    g = sf.grid(1, 3)
    ax = sf.add_ax(g[0, 0])
    S = rd("E2_sn_critical_values.json")["cells"]
    F = rd("E2_fixed_critical_values.json")["cells"]
    H = sorted(h for h in S if .05 <= float(h) <= .99)
    ax.plot([float(h) for h in H], [math.sqrt(S[h]["0.950"][1] / S["0.50"]["0.950"][1]) for h in H], color=BLUE, lw=LW)
    HF = [h for h in F if .05 <= float(h) <= .99]
    for m, c, ls in ((1, ORANGE, DASH["HI1"]), (4, GREEN, DASH["HI4"]), (16, PURPLE, DASH["HI16"])):
        ax.plot([float(h) for h in HF], [F[h][f"HI|{m}|0.05"][1] / F["0.50"][f"HI|{m}|0.05"][1] for h in HF], color=c, lw=LW, ls=ls)
    ax.set_yscale("log")
    logticks(ax, "y", [.3, 1, 3, 10], ["0.3", "1", "3", "10"])
    ax.set_xlabel("Hurst index $H$")
    ax.set_ylabel("cutoff / cutoff at $H=1/2$")
    annotate.add_reference(ax, x=.5)
    ax.set_xlim(.03, 1)
    b = sf.add_ax(g[0, 1])
    E = rd("E9_size.json")
    hh = list(E)
    for k, c in (("SN", BLUE), ("HI1", ORANGE), ("HI4", GREEN), ("HI16", PURPLE)):
        b.plot([float(h) for h in hh], [max(100 * E[h][k][0], 1e-3) for h in hh], color=c, lw=LW, ls=DASH[k])
    b.set_yscale("log")
    b.set_ylim(.02, 110)
    logticks(b, "y", [.1, 1, 5, 20, 100])
    b.set_xlabel("Hurst index $H$")
    b.set_ylabel("limit size with the $H=1/2$ cutoff (%)")
    annotate.add_reference(b, y=5)
    b.set_xlim(.03, 1)
    c = sf.add_ax(g[0, 2])
    D, C = rd("E9_surface.json"), rd("E1_surface_certificate.json")["levels"]
    x = np.array(D["H"])
    for p, col, ls in (("0.900", ORANGE, DASH["HI1"]), ("0.950", BLUE, DASH["SN"]), ("0.990", GREEN, DASH["HI4"])):
        i = [j for j in range(len(x)) if x[j] < 1 - 1e-7]
        c.plot(x[i], np.maximum(np.abs([D["dev"][p][j][0] for j in i]), 1e-13), color=col, lw=LW * .8, ls=ls)
    w = max(v["bound"] for v in C.values())
    c.axhline(w, color=RED, lw=LW)
    c.text(.75, w * 1.7, "proved bound, every real $H$", ha="center", va="bottom", fontsize=T.fs("label"), color=T.text_colour("vermillion"))
    c.set_yscale("log")
    c.set_ylim(1e-13, 1e-6)
    logticks(c, "y", [1e-12, 1e-10, 1e-8, 1e-6], ["$10^{-12}$", "$10^{-10}$", "$10^{-8}$", "$10^{-6}$"])
    c.set_xlim(.5, 1)
    c.set_xlabel("Hurst index $H$")
    c.set_ylabel("|size $-$ nominal| of the formula")
    sf.letters()
    sf.add_key([Line2D([], [], color=q, lw=LW, ls=d) for q, d in zip((BLUE, ORANGE, GREEN, PURPLE), DASH.values())],
               ["Bartlett $T_H$ (c: 5%)", "periodogram, $m=1$ (c: Bartlett, 10%)", "$m=4$ (c: Bartlett, 1%)", "$m=16$"], where="bottom")
    return sf


def eigen(out):
    sf = StudioFigure(preset="elsarticle-3p", height_mm=64)
    g = sf.grid(1, 2)
    E = rd("E9_eig.json")
    a = sf.add_ax(g[0, 0])
    k = np.arange(1, 101)
    for (h, c), mk in zip((("0.1", RED), ("0.2", ORANGE), ("0.3", GREEN), ("0.5", GREY), ("0.7", SKY), ("0.9", BLUE)), "osD^vP"):
        a.plot(k, E["ev"][h], color=c, lw=LW, marker=mk, ms=2.6, mew=0, label=f"$H={h}$", markevery=[0, 1, 2, 3, 4, 6, 9, 14, 22, 34, 54, 84])
    a.set_xscale("log"); a.set_yscale("log")
    logticks(a, "x", [1, 3, 10, 30, 100]); logticks(a, "y", [.7, 1, 2, 3])
    a.set_xlim(.93, 110)
    a.set_xlabel("index $k$")
    a.set_ylabel(r"$\ell_k\,(k\pi)^{1+2H}/c_H$")
    key_inside(a, loc="upper right", ncol=2)
    b = sf.add_ax(g[0, 1])
    h = np.linspace(.05, .995, 400)
    B = 1 / (1 - np.cos(np.pi * h))
    b.fill_between(h, np.minimum(1, B), np.maximum(1, B), color=T.tint("blue", 14), lw=0)
    b.plot(h, B, color=BLUE, lw=LW); b.axhline(1, color=BLUE, lw=LW)
    X = sorted(E["ext"], key=float)
    OR = dark("orange", T.tint("blue", 14))
    for J, mk in (("125", "o"), ("2000", "s")):
        for s in (0, 1):
            b.plot([float(x) for x in X], [E["ext"][x][J][s] for x in X], ls="none", marker=mk, ms=3.6, mfc="white" if J == "125" else OR, mec=OR, mew=.9)
    b.set_yscale("log"); logticks(b, "y", [.5, 1, 2, 5, 10, 20, 50])
    b.set_xlabel("Hurst index $H$"); b.set_ylabel(r"extreme values of $\mathcal{Q}_H/\mathcal{N}_H$")
    b.set_xlim(.03, 1)
    sf.letters()
    sf.add_key([Patch(fc=T.tint("blue", 14), ec=BLUE), Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec=OR), Line2D([], [], ls="none", marker="s", ms=3.6, color=OR)],
               ["range allowed by the theorem", "extremes over 125 cosines", "extremes over 2000 cosines"], where="bottom")
    return sf


def contour(out):
    sf = StudioFigure(preset="elsarticle-3p", height_mm=60)
    g = sf.grid(1, 3)
    E, C = rd("E9_contour.json"), rd("E3_clock.json")
    cols = (("0.50", GREEN), ("0.75", BLUE), ("0.95", ORANGE))
    a = sf.add_ax(g[0, 0])
    for h, c in cols:
        a.plot(E[h]["t"], E[h]["f"], color=c, lw=LW, marker={"0.50": "o", "0.75": "s", "0.95": "D"}[h], ms=2.8, mew=0, markevery=(8 * [x for x, _ in cols].index(h), 24))
    a.set_xlim(0, 3); a.yaxis.set_major_locator(FixedLocator([0, .05, .1, .15])); a.set_xlabel("position $t$ on the contour"); a.set_ylabel("integrand")
    b = sf.add_ax(g[0, 1])
    for h, c in cols:
        v = [r for r in E[h]["conv"] if r[2] == r[2]]
        b.plot([r[1] for r in v], [max(r[2], 1e-16) for r in v], color=c, lw=LW, marker={"0.50": "o", "0.75": "s", "0.95": "D"}[h], ms=2.8, mew=0)
    v = E["0.75"]["conv"]
    b.plot([r[1] for r in v], [r[3] for r in v], color=BLUE, lw=LW, ls=(0, (3, 1.6)))
    b.set_yscale("log"); b.set_ylim(1e-14, 1); logticks(b, "y", [1e-12, 1e-8, 1e-4, 1], ["$10^{-12}$", "$10^{-8}$", "$10^{-4}$", "1"])
    b.set_xlabel("integrand evaluations"); b.set_ylabel("error of the probability")
    d = sf.add_ax(g[0, 2])
    x = np.arange(3)
    for i, (h, c) in enumerate(cols):
        r = C[h]
        for j, (s, e, col) in enumerate(((r["old_setup"], r["old_eval"], GREY), (r["new_setup"], r["new_eval"], BLUE))):
            d.bar(i + (j - .5) * .38, s + e, .34, color=T.tint("neutral", 22) if j == 0 else T.tint("blue", 22), ec=col, lw=.6)
            d.bar(i + (j - .5) * .38, e, .34, color=col)
    d.set_yscale("log"); d.set_ylim(.01, 20); logticks(d, "y", [.01, .1, 1, 10])
    d.set_xticks(x, [f"$H={float(h):g}$" for h, _ in cols]); d.set_ylabel("seconds per probability")
    sf.letters()
    sf.add_key([Line2D([], [], color=c, lw=LW, marker=k, ms=2.8, mew=0) for (_, c), k in zip(cols, "osD")] + [Line2D([], [], color=BLUE, lw=LW, ls=(0, (3, 1.6))), Patch(fc=GREY), Patch(fc=BLUE)],
               [f"$H={float(h):g}$" for h, _ in cols] + ["proved bound ($H=0.75$)", "truncation route", "contour formula"], where="bottom")
    return sf


MOD = (("fgn", "fractional Gaussian noise"), ("arfima0", "ARFIMA$(0,d,0)$"), ("arfima1p", r"ARFIMA$(1,d,0)$, $\phi=0.5$"), ("arfima1m", r"ARFIMA$(1,d,0)$, $\phi=-0.5$"))


def finite(out):
    sf = StudioFigure(preset="elsarticle-3p", height_mm=92)
    g = sf.grid(2, 4)
    bg = "#BFD6CE"                                          # the darkest overlap of the two bands
    P = (("SN", "", dark("blue", bg)), ("HI", "4", dark("green", bg)), ("HI", "16", dark("purple", bg)))
    for j, (m, name) in enumerate(MOD):
        A = [r for f in glob.glob(os.path.join(OLD, f"E3_rates_{m}_*.csv")) for r in csv.DictReader(open(f)) if r["cv_label"] == "own_limit" and abs(float(r["alpha"]) - .05) < 1e-9]
        B = [r for f in glob.glob(os.path.join(OLD, f"E3b_plugin_v2_{m}_*.csv")) for r in csv.DictReader(open(f)) if abs(float(r["alpha"]) - .05) < 1e-9]
        for i, (R, key) in enumerate(((A, "rejection_rate"), (B, "mc_rate"))):
            ax = sf.add_ax(g[i, j])
            for proc, k, c in P:
                S = [r for r in R if r["procedure"] == proc and (not k or str(int(float(r["param"] or 0))) == k) and (i == 0 or r["rule"] == ("plugin_exact" if proc == "SN" else "plugin_exact_trunc"))]
                assert S, (m, proc, k, i, {r.get("rule") for r in R})
                ns = sorted({int(r["n"]) for r in S})
                v = lambda n, h: [100 * float(r[key]) for r in S if int(r["n"]) == n and abs(float(r["H"]) - h) < 1e-9][0]
                lo, hi = [min(v(n, h) for h in (.5, .6, .7, .8, .9)) for n in ns], [max(v(n, h) for h in (.5, .6, .7, .8, .9)) for n in ns]
                if k != "16":
                    ax.fill_between(ns, lo, hi, color=c, alpha=.16, lw=0)
                ax.plot(ns, [v(n, .7) for n in ns], color=c, lw=LW, marker={"SN": "o", "HI4": "s", "HI16": "D"}[proc + k], ms=2.8, mew=0)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1.7, 26); ax.set_xlim(45, 2300)
            logticks(ax, "x", [50, 200, 1000]); logticks(ax, "y", [2, 5, 10, 20])
            annotate.add_reference(ax, y=5)
            if i == 0:
                ax.set_title(name, fontsize=T.fs("label"), pad=3)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("sample size $n$")
            if j == 0:
                ax.set_ylabel(("size, $H$ known (%)", "size, $H$ estimated (%)")[i])
            else:
                ax.tick_params(labelleft=False)
    sf.add_key([Line2D([], [], color=c, lw=LW, marker=k, ms=2.8, mew=0) for (*_, c), k in zip(P, "osD")] + [Patch(fc=T.tint("neutral", 25))],
               ["Bartlett $T_n$", "periodogram, $m=4$", "periodogram, $m=16$", "range over $H=0.5,\\ldots,0.9$"], where="bottom")
    return sf


def power(out):
    sf = StudioFigure(preset="elsarticle-3p", height_mm=60)
    g = sf.grid(1, 3)
    from scipy.stats import norm
    a = sf.add_ax(g[0, 0])
    R = rows("E7_power_H0.75.csv")
    x = np.linspace(0, 6, 121)
    a.plot(x, norm.sf(1.96 - x) + norm.cdf(-1.96 - x), color=GREY, lw=LW * .6)
    for m, c in ((1, ORANGE), (4, GREEN), (16, PURPLE)):
        v = [(float(r["c"]), float(r["power"])) for r in R if r["procedure"] == "HI" and r["param"] == str(m)]
        a.plot(*zip(*sorted(v)), color=c, lw=LW, ls=DASH[f"HI{m}"])
    v = sorted((float(r["c"]), float(r["power"])) for r in R if r["procedure"] == "SN")
    a.plot(*zip(*v), color=BLUE, lw=LW)
    p = rd("E4_power_0.75.json")["power"]
    a.plot([float(d) for d in p], [p[d][0] for d in p], ls="none", marker="o", ms=3, mfc="white", mec=BLUE, mew=.9)
    a.set_xlabel(r"mean shift $\delta$ (sd of $\bar x_n$)"); a.set_ylabel("limit power"); a.set_xlim(0, 6); a.set_ylim(0, 1.01)
    b = sf.add_ax(g[0, 1])
    hs = ("0.50", "0.60", "0.70", "0.75", "0.80", "0.90")
    get = lambda h, pr, k: [float(r["power"]) for r in rows(f"E7_power_H{h}.csv") if r["procedure"] == pr and (not k or r["param"] == k) and abs(float(r["c"]) - 2.8) < 1e-9][0]
    for pr, k, c in (("HI", "1", ORANGE), ("HI", "4", GREEN), ("HI", "16", PURPLE)):
        b.plot([float(h) for h in hs], [get(h, pr, k) for h in hs], color=c, lw=LW, ls=DASH["HI" + k])
    hc = hs + ("0.99",)
    b.plot([float(h) for h in hc], [rd(f"E4_power_{h}.json")["power"]["2.8"][0] for h in hc], color=BLUE, lw=LW, marker="o", ms=3, mfc="white", mec=BLUE, mew=.9)
    b.axhline(.7995, color=GREY, lw=LW * .6)
    b.set_xlabel("Hurst index $H$"); b.set_ylabel(r"limit power at $\delta=2.8$"); b.set_ylim(.3, .85)
    d = sf.add_ax(g[0, 2])
    E = [r for f in glob.glob(os.path.join(OLD, "E3_rates_arfima1p_*.csv")) for r in csv.DictReader(open(f)) if r["cv_label"] == "own_limit" and abs(float(r["alpha"]) - .05) < 1e-9 and r["n"] == "100" and abs(float(r["H"]) - .7) < 1e-9]
    pts = []
    for m in (1, 2, 4, 8, 16):
        s = [100 * float(r["rejection_rate"]) for r in E if r["procedure"] == "HI" and str(int(float(r["param"] or 0))) == str(m)]
        pts.append((s[0], get("0.70", "HI", str(m)), m))
    d.plot([q[0] for q in pts], [q[1] for q in pts], color=GREY, lw=LW * .8, marker="o", ms=3, mfc=GREY, mew=0)
    s = [100 * float(r["rejection_rate"]) for r in E if r["procedure"] == "SN"][0]
    ps = rd("E4_power_0.70.json")["power"]["2.8"][0]
    d.plot([s], [ps], marker="s", ms=4, color=BLUE, ls="none")
    annotate.place_2d_labels(d, [dict(x=q[0], y=q[1], label=f"$m={q[2]}$", colour="neutral") for q in pts if q[2] in (1, 2, 4, 8, 16)] + [dict(x=s, y=ps, label="$T_n$", colour="blue")], studio=sf)
    d.set_xlabel("exact size at $n=100$ (%)"); d.set_ylabel(r"limit power at $\delta=2.8$")
    sf.letters()
    sf.add_key([Line2D([], [], color=c, lw=LW, ls=k) for c, k in zip((BLUE, ORANGE, GREEN, PURPLE), DASH.values())] + [Line2D([], [], color=GREY, lw=LW * .6)],
               ["Bartlett (circles: certified)", "periodogram, $m=1$", "$m=4$", "$m=16$", "known-variance $z$ test"], where="bottom")
    return sf


def audit(out):
    sf = StudioFigure(preset="elsarticle-3p", height_mm=62)
    g = sf.grid(1, 2, width_ratios=[1.45, 1])
    a = sf.add_ax(g[0, 0])
    R = rd("E4_audit_hi.json")
    d = np.array([float(r["H"]) - .5 for r in R]); s = np.array([100 * r["size"] for r in R]); m = np.array([r["m"] for r in R])
    N = [r for r in rows("E4_audit_hi_neg_design.csv") if r["n"] == "10000"]
    ds = sorted(set(d.round(2)))
    pos = {x: i for i, x in enumerate(ds)}
    a.axhspan(5 - .654, 5 + .654, color=BAND, lw=0)
    a.axhline(5, color=GREY, lw=.6)
    a.plot([pos[round(x, 2)] + (k - 8.5) * .045 for x, k in zip(d, m)], s, ls="none", marker="o", ms=2.6, color=BLUE, mew=0)
    a.plot([pos[round(float(r["delta"]), 2)] + (int(r["m"]) - 8.5) * .045 for r in N], [100 * float(r["size_arfima0"]) for r in N], ls="none", marker="o", ms=2.8, mfc="white", mec=dark("orange", BAND), mew=.7)
    a.set_yscale("log"); a.set_ylim(2.8, 32); logticks(a, "y", [3, 5, 10, 20, 30])
    a.set_xticks(range(len(ds)), [neg(x) for x in ds]); a.set_xlabel(r"memory $H-1/2$, and within each group $m=1,\ldots,16$"); a.set_ylabel("actual size at nominal 5% (%)")
    b = sf.add_ax(g[0, 1])
    Q = rd("E4_audit_sn.json")
    hs = sorted({r["H"] for r in Q}, key=float)
    mk = {.1: ("o", BLUE), .05: ("s", dark("orange", BAND)), .025: ("^", dark("green", BAND)), .01: ("D", dark("purple", BAND))}
    for al in sorted({r["alpha"] for r in Q}, reverse=True):
        v = [(hs.index(r["H"]), 1e2 * (r["size"] - r["alpha"]) / (100 * math.sqrt(r["alpha"] * (1 - r["alpha"]) / 50000))) for r in Q if r["alpha"] == al]
        key = min(mk, key=lambda z: abs(z - al))
        b.plot(*zip(*v), ls="none", marker=mk[key][0], ms=3.4, color=mk[key][1], mew=0, label=f"{100*al:g}%")
    b.axhspan(-3, 3, color=BAND, lw=0, zorder=0); b.axhline(0, color=GREY, lw=.6)
    b.set_yscale("symlog", linthresh=4); b.set_ylim(-40, 8); b.yaxis.set_major_locator(FixedLocator([-30, -10, -3, 0, 3])); b.yaxis.set_minor_locator(NullLocator())
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}".replace("-", "$-$")))
    b.set_xticks(range(len(hs)), [f"{float(h):g}" for h in hs]); b.set_xlabel("Hurst index $H$"); b.set_ylabel("size error (Monte Carlo s.e.)")
    sf.letters()
    sf.add_key([Line2D([], [], ls="none", marker="o", ms=2.6, color=BLUE), Line2D([], [], ls="none", marker="o", ms=2.8, mfc="white", mec=dark("orange", BAND))], ["limit law", "inferred finite design"], where="bottom")
    key_inside(b, loc="lower right", ncol=2, title="nominal level", title_fontsize=T.fs("legend"))
    return sf


def unknown(out):
    sf = StudioFigure(preset="elsarticle-3p", height_mm=62)
    g = sf.grid(1, 3)
    say = lambda ax, x, y, t, c, **kw: ax.text(x, y, t, fontsize=T.fs("label"), color=T.text_colour(c), **kw)
    a = sf.add_ax(g[0, 0])
    for h, mk, (x, y) in (("0.99", "D", (.70, 23.5)), ("0.95", "s", (.755, 11.7)), ("0.9", "o", (.66, 7.6))):
        E = rd(f"E5_interval_48_{h}.json")
        a.plot(E["H"], E["length"], color=BLUE, lw=LW, marker=mk, ms=2.8, mew=0, markevery=2)
        say(a, x, y, rf"$\bar H={h}$", "blue", ha="center", va="bottom" if h != "0.9" else "top")
    a.plot(E["H"], E["known"], color=GREY, lw=LW, ls=(0, (3, 1.6)))
    E = rd("E5_interval_48_0.99.json")
    a.plot(E["H"], E["known"], color=GREY, lw=LW, ls=(0, (3, 1.6)))
    say(a, .75, 3.75, "$H$ known", "neutral", ha="center", va="top")
    a.set_yscale("log"); a.set_ylim(2.8, 34); logticks(a, "y", [3, 5, 10, 20, 30])
    a.set_xlabel("Hurst index $H$"); a.set_ylabel(r"mean length (sd of $\bar x$)"); a.set_xlim(.48, 1.01)
    b = sf.add_ax(g[0, 1])
    F = rd("E6_benchmark.json")["n"]
    names = (("Naive t8", "naive", GREY), ("Subsampling", "subsampling", GREY), ("ADG-MAC", "MAC", GREY), ("HI-LW", "LW", GREY), ("HI-ELW", "ELW", GREY), ("HI-Up", "Upper", GREY), ("HI at Hbar", "", GREEN), ("LF 0.9", "LF", BLUE))
    for n, full in (("500", False), ("100", True)):
        for k, nm, c in names:
            r = F[n]["family"]["0.9"][k]
            b.plot([r["length"]], [100 * r["worst"]], ls="none", marker={GREY: "o", GREEN: "s", BLUE: "D"}[c], ms={GREY: 3.6, GREEN: 6, BLUE: 3.4}[c], color=c, mfc=c if full else "none", mec=c, mew=.9)
    b.set_yscale("log"); b.set_xscale("log"); logticks(b, "y", [5, 10, 20, 50]); logticks(b, "x", [3, 5, 10, 20])
    b.set_xlim(2, 24); b.set_ylim(3.6, 80)
    annotate.add_reference(b, y=5)
    b.set_xlabel(r"mean length (sd of $\bar x$)"); b.set_ylabel("worst miss rate, $H\\leq0.9$ (%)")
    off = {"Naive t8": (1.1, 1), "Subsampling": (1.1, 1), "ADG-MAC": (1.09, 1.08), "HI-LW": (1.09, 1.06), "HI-ELW": (1.09, .93), "HI-Up": (.98, 1.14)}
    for k, nm, c in names:
        if k in off:
            r = F["100"]["family"]["0.9"][k]
            say(b, r["length"] * off[k][0], 100 * r["worst"] * off[k][1], nm, "neutral", va="center" if k != "HI-Up" else "bottom", ha="left" if k != "HI-Up" else "center")
    d = sf.add_ax(g[0, 2])
    D = F["500"]["designs"]
    hs = sorted({float(k.split("|")[2]) for k in D if k.startswith("grid")})
    for m, c, cn, mk, nm, (x, y) in (("ADG-MAC", ORANGE, "orange", "^", "MAC", (.62, 11.4)), ("HI-LW", GREY, "neutral", "o", "LW", (.66, 9.2)), ("HI-Up", PURPLE, "purple", "s", "Upper", (.62, 3.9)), ("LF 0.95", BLUE, "blue", "D", "LF", (.62, 5.6))):
        d.plot([h for h in hs if h <= .951], [100 * max(v[m][0] for k, v in D.items() if k.startswith("grid") and abs(float(k.split("|")[2]) - h) < 1e-9) for h in hs if h <= .951], color=c, lw=LW, marker=mk, ms=2.8, mew=0)
        say(d, x, y, nm, cn, ha="center", va="top" if nm == "Upper" else "bottom")
    annotate.add_reference(d, y=5); d.set_ylim(0, 19); d.set_xlim(.48, .97); d.yaxis.set_major_locator(FixedLocator([0, 5, 10, 15]))
    d.set_xlabel("Hurst index $H$"); d.set_ylabel("worst miss rate at $H$ (%)")
    sf.letters()
    sf.add_key([Line2D([], [], ls="none", marker="D", ms=3.8, color=BLUE), Line2D([], [], ls="none", marker="s", ms=5, color=GREEN), Line2D([], [], ls="none", marker="o", ms=3.6, color=GREY), Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec=GREY)],
               ["(b) LF interval", r"$\tau_{n,4}$ with the cutoff at $\bar H$", "filled: $n=100$", "open: $n=500$"], where="bottom")
    return sf


def series(name):
    if name == "nile":
        r = list(csv.reader(open(os.path.join(ROOT, "data", "nile_minima_622_1284.csv"), encoding="utf-8")))
        v = [x for x in r if x and x[0].strip().lstrip("-").replace(".", "").isdigit()]
        return [float(x[0]) for x in v], [float(x[-1]) for x in v]
    t = open(os.path.join(ROOT, "data", "series", "NBSdiff1kg.R")).read()
    import re
    t = t[t.index("c(") + 2:]
    v = [-20 + .01 * float(x) for x in re.findall(r"-?\d+\.?\d*", t[:t.index(")")])]
    return list(range(1, len(v) + 1)), v


def empirical(out):
    sf = StudioFigure(preset="elsarticle-3p", height_mm=98)
    g = sf.grid(2, 2, width_ratios=[1.25, 1])
    for i, (nm, xl, yl, sc) in enumerate((("nile", "year AD", "minimum level (cm)", 1), ("nbs", "measurement", "deviation (source units)", 1))):
        E = rd(f"E7_{nm}.json")
        x, y = series(nm)
        assert len(y) == E["n"] and abs(np.mean(y) - E["mean"]) < 1e-9 * abs(E["mean"]) + 1e-9, (nm, len(y), np.mean(y), E["mean"])
        a = sf.add_ax(g[i, 0])
        a.plot(x, y, color=GREY, lw=.55)
        a.axhline(E["mean"], color=INK, lw=.8, ls=(0, (3, 1.6)))
        a.set_xlabel(xl); a.set_ylabel(yl); a.set_xlim(min(x), max(x))
        b = sf.add_ax(g[i, 1])
        L = [("Bartlett", E["tests"]["SN"]["half"]["ci"], GREY), ("$m=4$", E["tests"]["HI4"]["half"]["ci"], GREY), ("Bartlett", E["tests"]["SN"]["lw"]["ci"], BLUE), ("$m=4$", E["tests"]["HI4"]["lw"]["ci"], BLUE)]
        L += [(rf"LF, $\bar H={h}$", E["lf"][h], ORANGE) for h in ("0.9", "0.95", "0.99")]
        for j, (lab, ci, c) in enumerate(L):
            yy = len(L) - 1 - j
            b.plot(ci, [yy, yy], color=c, lw=LW * 2.2, solid_capstyle="butt")
        b.axvline(E["mean"], color=INK, lw=.8, ls=(0, (3, 1.6)))
        b.set_yticks(range(len(L)), [q[0] for q in L[::-1]]); b.set_ylim(-.6, len(L) - .4); b.tick_params(axis="y", length=0)
        b.set_xlabel(("mean level (cm)", "mean deviation (source units)")[i])
        if i:
            b.xaxis.set_major_locator(FixedLocator([-19.50, -19.48, -19.46])); b.set_xlim(-19.505, -19.448)
            for q in (a.yaxis, b.xaxis):
                q.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.2f}".replace("-", "$-$")))
    sf.letters()
    sf.add_key([Line2D([], [], color=c, lw=LW * 2.2) for c in (GREY, BLUE, ORANGE)] + [Line2D([], [], color=INK, lw=.8, ls=(0, (3, 1.6)))], ["short-memory cutoff", r"certified cutoff at $\hat H$", "unknown memory (LF)", "sample mean"], where="bottom")
    return sf


FIGS = dict(fig3_critical=critical, fig1_eigenvalues=eigen, fig2_contour=contour, fig4_finite=finite, fig5_unknown=unknown, fig6_power=power, fig7_empirical=empirical, fig8_audit=audit)

if __name__ == "__main__":
    out = sys.argv[1]
    for n in sys.argv[2:] or FIGS:
        sf = FIGS[n](out)
        r = sf.save_and_verify(out, n)
        print(n, r if not isinstance(r, dict) else {k: r[k] for k in list(r)[:12]})
