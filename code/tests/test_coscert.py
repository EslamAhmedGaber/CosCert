"""Unit and stress tests of the coscert package.  Run:  python -m pytest -q tests  (or  python tests/test_coscert.py)"""
import math, os, sys
import numpy as np
from scipy import integrate, stats
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from flint import arb, acb, arb_mat, ctx
from coscert.law import Bridge, FiniteForm, closed_forms, PI
from coscert.gram import Gram, ewc_law, hi_law

f = lambda x: float(x.mid())


def bridge_kernel(H):
    R = lambda r, s: .5 * (r ** (2 * H) + s ** (2 * H) - np.abs(r - s) ** (2 * H))
    return lambda r, s: R(r, s) - s * R(r, 1.) - r * R(1., s) + r * s


def test_closed_traces():
    """tr K, ||K||^2 and sum g_k^2 against quadrature of the kernel"""
    for H in (.2, .5, .75, .95):
        tr, hs, g2 = [f(x) for x in closed_forms(arb(H))]
        K = bridge_kernel(H)
        assert abs(tr - integrate.quad(lambda r: K(r, r), 0, 1, epsabs=1e-13)[0]) < 1e-10
        g = lambda r: .5 * (1 + r ** (2 * H) - (1 - r) ** (2 * H)) - r
        assert abs(g2 - integrate.quad(lambda r: g(r) ** 2, 0, 1, epsabs=1e-13)[0]) < 1e-10
        v = 2 * integrate.dblquad(lambda s, r: K(r, s) ** 2, 0, 1, 0, lambda r: r, epsabs=1e-9)[0]
        assert abs(hs - v) < 2e-7, (H, hs, v)
    assert abs(f(closed_forms(arb(.5))[1]) - 1 / 90) < 1e-15


def test_spectral_representation():
    """G_kl = c_H (k pi)^(1-2H) delta_kl - 4H(2H-1)/Gamma(2-2H) int s^(3-2H)(1-(-1)^k e^-s)/((s^2+x_k^2)(s^2+x_l^2)) ds"""
    for H in (.15, .35, .6, .9):
        G = Gram(H, 12)
        cH = math.gamma(2 * H + 1) * math.sin(math.pi * H)
        for k, l in ((1, 1), (2, 2), (1, 3), (2, 8), (5, 11), (12, 12)):
            a, b = k * math.pi, l * math.pi
            h = lambda s: s ** (3 - 2 * H) * (1 - (-1) ** k * math.exp(-s)) / ((s * s + a * a) * (s * s + b * b))
            I = integrate.quad(h, 0, 50, limit=400, epsabs=1e-14)[0] + integrate.quad(lambda u: h(1 / u) / u ** 2, 0, 1 / 50, limit=400, epsabs=1e-14)[0]
            v = (cH * a ** (1 - 2 * H) if k == l else 0) - 4 * H * (2 * H - 1) / math.gamma(2 - 2 * H) * I
            assert abs(v - f(G.G(k, l))) < 1e-8, (H, k, l, v, f(G.G(k, l)))


def test_eigenvalue_bounds():
    """Theorem 3: c_H (k pi)^(-1-2H) times [1, 1/(1-cos pi H)] (in the right order) brackets the k-th eigenvalue"""
    for H in (.1, .3, .45, .6, .8, .97):
        n = 160
        G = Gram(H, n)
        M = np.array([[f(G.G(k, l)) / (k * l * math.pi ** 2) for l in range(1, n + 1)] for k in range(1, n + 1)])
        lam = np.sort(np.linalg.eigvalsh(M))[::-1][:30]          # compression: lower bounds of the true eigenvalues
        r = lam * (np.arange(1, 31) * math.pi) ** (1 + 2 * H) / (math.gamma(2 * H + 1) * math.sin(math.pi * H))
        lo, hi = sorted((1., 1 / (1 - math.cos(math.pi * H))))
        assert r.min() > lo - 2e-3 and r.max() < hi + 1e-9, (H, r.min(), r.max(), lo, hi)


def test_conditional_variance():
    """Var(Z | bridge) = 2H Gamma(3-2H) Gamma(H+1/2)/Gamma(3/2-H): limit of Var(Z | first n coordinates)"""
    for H in (.3, .7):
        lam = 2 * H * math.gamma(3 - 2 * H) * math.gamma(H + .5) / math.gamma(1.5 - H)
        v = []
        for n in (40, 80, 160):
            G = Gram(H, n)
            ev = range(2, n + 1, 2)
            A = np.array([[f(G.G(k, l)) for l in ev] for k in ev])
            g = np.array([f(G.G(0, l)) for l in ev])
            v.append(1 - g @ np.linalg.solve(A, g))
        assert v[0] > v[1] > v[2] > lam and v[2] - lam < 5e-3, (H, v, lam)


def test_half_closed_law():
    """H = 1/2: EWC is Student t; Bartlett 95% value of Abadir and Paruolo"""
    for B in (1, 3, 8):
        t = stats.t.ppf(.975, B)
        assert abs(f(ewc_law(arb(.5), B).sf(arb(t) ** 2)) - .05) < 1e-11
        t = stats.t.ppf(.975, 2 * B)
        assert abs(f(hi_law(arb(.5), B).sf(arb(t) ** 2)) - .05) < 1e-11
    assert abs(math.sqrt(Bridge(arb(.5)).quantile(.05, 45.)[1]) - 6.74731) < 1e-3


def test_noncentral_student():
    for B, d in ((4, 1.), (8, 2.8), (16, 3.5)):
        t = stats.t.ppf(.975, B)
        want = 1 - stats.nct.cdf(t, B, d) + stats.nct.cdf(-t, B, d)
        r = ewc_law(arb(.5), B).sf(arb(t) ** 2, delta=d)
        assert abs(f(r) - want) < 1e-8 + 2 * float(r.rad()), (B, d, f(r), want)


def imhof(A, g, c):
    n = len(g)
    S = np.block([[np.ones((1, 1)), g[None]], [g[:, None], A]])
    L = np.linalg.cholesky(S)
    th = np.linalg.eigvalsh(L.T @ np.diag(np.r_[1., -c * np.ones(n)]) @ L)
    h = lambda u: math.sin(.5 * np.arctan(th * u).sum()) / (u * np.exp(.25 * np.log1p((th * u) ** 2).sum()))
    return .5 + (integrate.quad(h, 0, 5, limit=500, epsabs=1e-13)[0] + integrate.quad(lambda v: h(1 / v) / v ** 2, 0, .2, limit=2000, epsabs=1e-12)[0]) / math.pi


def test_random_forms():
    """random covariances, including nearly singular ones, against Imhof's integral"""
    rng = np.random.default_rng(5)
    for n in (2, 5, 12):
        for s in (0., 2.):
            B = rng.standard_normal((n + 1, n + 3)) * np.exp(-s * np.arange(n + 3) / n)
            S = B @ B.T
            S /= S[0, 0]
            A, g = S[1:, 1:], S[1:, 0]
            law = FiniteForm(arb_mat(n, n, A.ravel().tolist()), [arb(x) for x in g])
            for c in (.05, 1., 30.):
                r = law.sf(c)
                assert abs(f(r) - imhof(A, g, c)) < 1e-8 + float(r.rad()), (n, s, c, r, imhof(A, g, c))


def test_extreme_inputs():
    """the enclosure stays inside [0, 1], is monotone in c, and opens up instead of failing"""
    for H in ("0.02", "0.3", "0.5", "0.75", "0.99", "0.999999"):
        law = Bridge(arb(H))
        prev = arb(1)
        for c in (1e-8, 1e-3, .5, 20., 1e3, 1e6, 1e12, 1e30):
            r = law.sf(arb(c))
            assert r.is_finite() and r.upper() >= 0 and r.lower() <= 1
            assert r.lower() <= prev.upper()
            prev = r
        assert float(law.sf(arb(1e30)).upper()) < 1e-9 or H == "0.02"


def test_edge_limit():
    """(1-H) q_p(H) -> C_p"""
    a = [(1 - H) * Bridge(arb(repr(H))).quantile(.05, 69.76 / (1 - H))[1] for H in (.999, .9999)]
    assert abs(a[1] - 69.76) < .02 and abs(a[0] - a[1]) < .2, a


def test_finite_sample_contour():
    """exact size of T_n for Gaussian white noise, n = 30, against simulation"""
    n = 30
    D = np.tril(np.ones((n, n))) @ (np.eye(n) - 1 / n)
    M = D.T @ D / n ** 2
    w, V = np.linalg.eigh(M)
    k = w > 1e-14
    U = V[:, k] * np.sqrt(w[k])
    law = FiniteForm(arb_mat(U.shape[1], U.shape[1], (U.T @ U).ravel().tolist()), [arb(0)] * U.shape[1])
    x = np.random.default_rng(1).standard_normal((200000, n))
    T = n * x.mean(1) ** 2 / np.einsum("ij,jk,ik->i", x, M, x)
    p = f(law.sf(45.526))
    assert abs((T > 45.526).mean() - p) < 4 * math.sqrt(p * (1 - p) / 2e5)


def test_critical_value_formula():
    """formula (12) against direct enclosures: size within 3.4e-8 of nominal at random real H, including H near 1"""
    from coscert.api import cutoff
    hs = list(np.random.default_rng(3).uniform(.5, 1, 6)) + [.5, .9999, 1 - 1e-6]
    for H in hs:
        law = Bridge(arb(repr(float(H))))
        for a in (.2, .1, .05, .025, .02, .01):
            r = law.sf(arb(cutoff(H, a)))
            assert abs(f(r) - a) + float(r.rad()) <= 3.4e-8, (H, a, r)


def test_kpss_quantiles():
    """the exact level-stationarity (Cramer-von Mises) quantiles printed in the audit ledger, against the product formula of the law"""
    import csv
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    rows = [r for r in csv.DictReader(open(os.path.join(root, "data", "archive_v1", "E4_audit_half.csv"), encoding="utf-8")) if r["source"] == "KPSS1992" and "eta_mu" in r["ledger_id"]]
    assert len(rows) == 4
    def g(u, x):                                               # Im(exp(-iux) E exp(iuX))/u with E exp(-sX) = (z/sinh z)^(1/2), z = (2s)^(1/2)
        z = np.sqrt(-2j * u)
        return (np.exp(-1j * u * x + .5 * (np.log(2 * z) - z - np.log1p(-np.exp(-2 * z))))).imag / u
    for r in rows:
        x = float(r["exact_cv"])
        p = .5 + integrate.quad(g, 0, 900, args=(x,), limit=4000, epsabs=1e-10)[0] / math.pi
        assert abs(p - float(r["alpha"])) < 1e-8, (r["ledger_id"], p)


def _statistic_by_definition(x, mu0):
    n, m = len(x), sum(x) / len(x)
    s = 0.
    d = 0.
    for v in x:
        s += v - m
        d += s * s
    return n * (m - mu0) ** 2 / (d / n ** 2)


def test_statistic_and_pvalue():
    from coscert.api import statistic, test_mean as mean_test
    x = np.random.default_rng(8).standard_normal(77)
    assert abs(statistic(x, .3) / _statistic_by_definition(x, .3) - 1) < 1e-12
    r = mean_test(x, .3, .7)
    assert 0 <= r["pvalue"][0] <= r["pvalue"][1] <= 1 and r["reject"] == (r["pvalue"][1] < .05)


def test_interval_unknown_memory():
    """equivariance under x -> a + b x, a bounded interval for wild samples, and the calibrated miss rate at both ends of the range"""
    from coscert.interval import MeanInterval, limit_cov, memory_grid, confidence_interval
    hs = memory_grid(.9)[::4]
    T = MeanInterval([limit_cov(H, 12) for H in hs], hs)
    T.fit(.05, 4000, 1)
    cut = T.calibrate(.05, 20000, 2)
    nc, L, B, E, _ = T.evaluate(.05, 20000, 2000, 3, cut)
    assert nc.max() < .056 and (T.weights() >= 0).all() and abs(T.weights().sum() - 1) < 1e-12
    assert cut <= 0 and (B <= L + 1e-9).all()
    rng = np.random.default_rng(4)
    for x in (rng.standard_normal(120), np.cumsum(rng.standard_normal(120)), rng.standard_cauchy(120)):
        a, b = confidence_interval(x, T)
        c, d = confidence_interval(5 - 2 * x, T)
        assert np.isfinite([a, b]).all() and a <= b and abs(c - (5 - 2 * b)) < 1e-6 * (b - a) + 1e-9 and abs(d - (5 - 2 * a)) < 1e-6 * (b - a) + 1e-9


if __name__ == "__main__":
    import time
    for k, v in sorted(globals().items()):
        if k.startswith("test_") and callable(v):
            t = time.time()
            v()
            print("ok  %-34s %.1fs" % (k, time.time() - t), flush=True)
