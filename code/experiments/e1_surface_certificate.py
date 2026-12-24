"""E1: proof data of the uniform certificate.  c_p(H) = exp(sum a_m T_m(4H-3))/(1-H) has size within the printed bound
of the nominal level at EVERY real H in [1/2, 1 - 1e-6].
usage: python e1_surface_certificate.py <cover|disc|nodes|fit> [part parts]   then   python e1_surface_certificate.py merge"""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from coscert.uniform import *
from coscert.law import Bridge
RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
LEV = list(KNODES)
HH, RHO, NCHEB, DEG = 32, 2.0, 36, 8


def coefs():
    return json.load(open(os.path.join(RES, "E1_coefficients.json")))["coef"]


def hgrid():
    g, x = [], 0.5
    while 1 - x > 1e-6:
        w = min(0.005, 0.05 * (1 - x))
        y = min(x + w, 1 - 1e-6)
        g.append((x, y))
        x = y
        if y == 1 - 1e-6:
            break
    return g


def main():
    cmd = sys.argv[1]
    part, parts = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    t0 = time.perf_counter()
    if cmd == "quant":                               # certified quantiles at 24 Chebyshev nodes of [1/2, 1]
        out = {}
        for j in range(part, 24, parts):
            H = 0.75 + 0.25 * math.cos(math.pi * (j + .5) / 24)
            S = Bridge(arb(H))
            r, c0 = {}, None
            for p in LEV:
                a = round(1 - float(p), 6)
                if c0 is None:
                    c0 = 8.0 / (1 - H)
                    while S.sf(arb(c0)) < a:
                        c0 /= 1.3
                    while S.sf(arb(c0)) > a:
                        c0 *= 1.3
                lo, q, hi = S.quantile(a, c0)
                r[p] = [lo, q, hi]
                c0 = q * 1.3
            out[repr(H)] = r
        json.dump(out, open(os.path.join(RES, f"E1_quant_{part}.json"), "w"))
    if cmd == "fit":
        Q = {}
        for f in sorted(os.listdir(RES)):
            if f.startswith("E1_quant_"):
                Q.update(json.load(open(os.path.join(RES, f))))
        H = np.array(sorted(float(h) for h in Q))
        assert len(H) == 24
        cf, tail = {}, {}
        for p in LEV:
            y = np.array([math.log(Q[repr(float(h))][p][1] * (1 - h)) for h in H])
            a = np.polynomial.chebyshev.chebfit(4 * H - 3, y, 20)
            cf[p] = ["%.10f" % t for t in a[:DEG + 1]]
            tail[p] = [float(t) for t in a[DEG + 1:]]
        json.dump(dict(coef=cf, dropped=tail, degree=DEG), open(os.path.join(RES, "E1_coefficients.json"), "w"), indent=1)
    if cmd == "cover":
        C = coefs()
        a = cover([C[p] for p in LEV], [KNODES[p] for p in LEV], HH, RHO, part / parts, (part + 1) / parts, max(1, 100 // parts))
        json.dump(dict(zip(LEV, a)), open(os.path.join(RES, f"E1_cover_{part}.json"), "w"))
    if cmd == "disc":
        C, g = coefs(), hgrid()
        out = [[a, b, discrepancy(a, b, [C[p] for p in LEV], [KNODES[p] for p in LEV], HH)] for a, b in g[part::parts]]
        json.dump(out, open(os.path.join(RES, f"E1_disc_{part}.json"), "w"))
    if cmd == "nodes":
        C, out = coefs(), {}
        ctx.prec = 100
        for j in range(part, NCHEB, parts):
            H = 0.75 + 0.25 * math.cos(math.pi * (j + .5) / NCHEB)
            S = Bridge(arb(H))
            out[j] = [H, [[float(u.mid()), float(u.rad())] for u in (fK_real(arb(H), C[p], HH, KNODES[p]) for p in LEV)],
                      [[float(u.mid()), float(u.rad())] for u in (S.sf(Surface(C[p])(arb(H))) for p in LEV)]]
        json.dump(out, open(os.path.join(RES, f"E1_nodes_{part}.json"), "w"))
    if cmd == "merge":
        load = lambda s: [json.load(open(os.path.join(RES, f))) for f in sorted(os.listdir(RES)) if f.startswith(s)]
        C, cov, dis, nod = coefs(), load("E1_cover_"), sorted(sum(load("E1_disc_"), [])), {}
        for d in load("E1_nodes_"):
            nod.update({int(k): v for k, v in d.items()})
        assert sorted(nod) == list(range(NCHEB))
        g = hgrid()
        assert [(a, b) for a, b, _ in dis] == g and g[0][0] == 0.5 and all(g[i][1] == g[i + 1][0] for i in range(len(g) - 1))
        x = [arb(4) * arb(nod[j][0]) - 3 for j in range(NCHEB)]
        out = {}
        for i, p in enumerate(LEV):
            al = 1 - arb(p)
            arcs = sorted(sum((c[p] for c in cov), []))
            assert arcs[0][0] == 0 and abs(arcs[-1][1] - 1) < 1e-15 and all(abs(u[1] - v[0]) < 1e-15 for u, v in zip(arcs, arcs[1:]))
            M = max(a[2] for a in arcs)
            wn = winding(arcs)
            assert wn < 0.01
            # Chebyshev coefficients of the interpolant (nodes are float-rounded cosines: solve in ball arithmetic)
            V = arb_mat(NCHEB, NCHEB, [(m * x[j].acos()).cos() for j in range(NCHEB) for m in range(NCHEB)])
            y = arb_mat(NCHEB, 1, [arb(*nod[j][1][i]) - al for j in range(NCHEB)])
            gm = V.solve(y)
            node = sum((gm[m, 0].abs_upper() for m in range(NCHEB)), arb(0))
            inter = 4 * arb(M) * arb(RHO) ** (1 - NCHEB) / (arb(RHO) - 1)
            D = max(sum(d[2][i]) for d in dis)
            tot = (node + inter + arb(D)).abs_upper()
            out[p] = dict(coef=C[p], M=M, winding=wn, arcs=len(arcs), node=float(node), interpolation=float(inter), discrepancy=D,
                          dropped=max(d[2][i][0] for d in dis), quad=max(d[2][i][1] for d in dis), trunc=max(d[2][i][2] for d in dis),
                          bound=float(tot), direct_node_dev=max(abs(nod[j][2][i][0] - 1 + float(p)) for j in nod))
            print(p, {k: v for k, v in out[p].items() if k != "coef"})
        json.dump(dict(levels=out, intervals=len(dis), H_range=[0.5, 1 - 1e-6], rho=RHO, nodes=NCHEB, head=HH),
                  open(os.path.join(RES, "E1_surface_certificate.json"), "w"), indent=1)
    print(cmd, part, "%.1fs" % (time.perf_counter() - t0))


main()
