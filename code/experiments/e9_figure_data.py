"""E9: data drawn in the figures and quoted in the text.  usage: python e9_figure_data.py size <part> <parts> | surface | eig | contour | merge"""
import json, math, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from coscert.law import *
from coscert.gram import Gram, ewc_law, hi_law
from coscert.uniform import Surface
RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
rd = lambda f: json.load(open(os.path.join(RES, f)))
HS = ["%.2f" % (.01 * i) for i in range(5, 100)]


def size(part, parts):
    """limit size of the nominal 5% tests that keep the short-memory critical value"""
    q0, out = 45.526085752448, {}
    for H in HS[part::parts]:
        h = 256 if float(H) < .25 else 128 if float(H) < .5 else 32
        S = Bridge(arb(H), h=h, J=max(512, 4 * h if h == 256 else 8 * h)).sf(arb(q0))
        r = {"SN": [float(S.mid()), float(S.rad())]}
        G = Gram(arb(H), 32)
        for m, t in ((1, 4.302652729911275), (4, 2.306004135204166), (16, 2.036933343460101)):
            p = hi_law(arb(H), m, G).sf(arb(t) ** 2)
            r[f"HI{m}"] = [float(p.mid()), float(p.rad())]
        p = ewc_law(arb(H), 8, G).sf(arb(2.306004135204166) ** 2)
        r["EWC8"] = [float(p.mid()), float(p.rad())]
        out[H] = r
    json.dump(out, open(os.path.join(RES, f"E9_size_{part}.json"), "w"))


def surface():
    """signed size error of the surface at 160 values of H that are not nodes"""
    E = rd("E1_surface_certificate.json")["levels"]
    H = [.5 + .5 * (i + .5) / 158 for i in range(156)] + [.995, .999, .9999, .99999, .999999]
    out = {p: [] for p in E}
    for x in H:
        S = Bridge(arb(repr(x)))
        for p in E:
            r = S.sf(Surface(E[p]["coef"])(arb(repr(x))), tol=1e-13) - (1 - arb(p))
            out[p].append([float(r.mid()), float(r.rad())])
    json.dump(dict(H=H, dev=out), open(os.path.join(RES, "E9_surface.json"), "w"))
    print({p: max(abs(a) for a, _ in v) for p, v in out.items()}, max(b for v in out.values() for _, b in v))


def cos_gram(H, J):
    """floating-point cosine Gram matrix (k, l >= 1); real and imaginary parts of the Kummer function from Gram"""
    G = Gram(arb(repr(H)), J)
    k = np.arange(1, J + 1)
    r = np.array([float(G.R[i].mid()) for i in range(1, J + 1)])
    M = np.zeros((J, J))
    a = k * r
    with np.errstate(divide="ignore", invalid="ignore"):
        M = 4 * H / math.pi * (a[None] - a[:, None]) / (k[:, None] ** 2 - k[None] ** 2.)
    M[(k[:, None] + k[None]) % 2 == 1] = 0
    M[np.arange(J), np.arange(J)] = [float(G.G(i, i).mid()) for i in range(1, J + 1)]
    return M


def eig():
    """bridge eigenvalues over c_H (k pi)^(-1-2H), and the extreme values of Q_H/N_H on the first J cosines"""
    from scipy.linalg import eigvalsh
    J, out = 2000, dict(J=2000, ev={}, ext={})
    k = np.arange(1, J + 1)
    for H in (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99):
        c = math.gamma(2 * H + 1) * math.sin(math.pi * H)
        M = cos_gram(H, J)
        w = np.sqrt(c * (k * math.pi) ** (1 - 2 * H))
        ex = {}
        for j in (125, 500, 2000):
            e = eigvalsh((M / w[:, None] / w[None])[:j, :j], subset_by_index=None)
            ex[j] = [float(e[0]), float(e[-1])]
        out["ext"][str(H)] = ex
        x = k * math.pi
        out["ev"][str(H)] = (eigvalsh(M / x[:, None] / x[None])[::-1][:100] / (c * x[:100] ** (-1 - 2 * H))).tolist()
        print(H, ex, [round(v, 4) for v in out["ev"][str(H)][:3]], 1 / (1 - math.cos(math.pi * H)), flush=True)
    json.dump(out, open(os.path.join(RES, "E9_eig.json"), "w"))


def contour():
    """integrand on the contour, and the error of the midpoint rule against its proved bound"""
    out = {}
    for H, c in (("0.50", 45.5261), ("0.75", 163.284), ("0.95", 1255.25)):
        S = Bridge(arb(H))
        phi, a, c = arb(.39), arb(.36), arb(c)
        t = [x for x in np.linspace(.005, 6, 300) if S.F(c, arb(float(x)), phi) is not None]
        P, info = S.sf(c, tol=1e-13, info=True)
        N = S.line_bound(c, phi + a) + S.line_bound(c, phi - a)
        conv = []
        for k in (1.2, 1.0, .8, .6, .5, .4, .3, .25, .2, .15):
            tot, j = arb(0), 0
            while j * k < 14:
                f = S.F(c, arb(k) * (j + arb(.5)), phi)
                if f is None:
                    break
                tot += f.imag
                j += 1
                if abs(float(f.imag.mid())) < 1e-17:
                    break
            e = abs(float((2 * arb(k) * tot / arb.pi() - P).mid()))
            conv.append([k, j, e, float((N / ((2 * arb.pi() * a / k).exp() - 1) / arb.pi()).mid())])
        out[H] = dict(c=float(c.mid()), P=float(P.mid()), rad=float(P.rad()), nodes=info["nodes"], step=info["step"], N=float(N.mid()), conv=conv,
                      t=[float(x) for x in t], f=[float(S.F(c, arb(float(x)), phi).imag.mid()) for x in t])
        print(H, out[H]["P"], out[H]["rad"], info["nodes"], [(a, b, "%.0e %.0e" % (c_, d)) for a, b, c_, d in conv])
    json.dump(out, open(os.path.join(RES, "E9_contour.json"), "w"))


if __name__ == "__main__":
    t0 = time.perf_counter()
    if sys.argv[1] == "size":
        size(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "merge":
        o = {}
        for f in sorted(os.listdir(RES)):
            if f.startswith("E9_size_"):
                o.update(rd(f))
                os.remove(os.path.join(RES, f))
        assert sorted(o) == HS
        json.dump({H: o[H] for H in HS}, open(os.path.join(RES, "E9_size.json"), "w"))
    else:
        dict(surface=surface, eig=eig, contour=contour)[sys.argv[1]]()
    print(sys.argv[1:], "%.0fs" % (time.perf_counter() - t0))
