"""Certified laws of self-normalised means under fractional noise, without a random remainder.

Every law treated here is that of a ratio T = Z^2 / D, where D is a positive quadratic form of the same Gaussian
family.  With A = Cov(coordinates of D), g = Cov(coordinates, Z) and Var Z = 1,

    P(T > c) = (2/pi) int_0^inf Im{ tanh(tau) M(cosh(tau)^2 / 2) } dt,      tau = t + i phi,  0 < phi < pi/4,
    M(w) = [ det(I + z A) (1 - 2 w u(z)) ]^(-1/2),   u(z) = 1 - z g'(I + z A)^{-1} g,   z = 2 c w,

(Theorem 1 of the paper).  The integrand is analytic in the strip 0 < Im(tau) < pi/4, so the midpoint sum converges
geometrically, and its error is bounded explicitly (Theorem 3).  For the Bartlett law the matrix is infinite; the modes
above the head are not simulated, truncated or bounded in probability: they enter the determinant through closed traces
and a deterministic perturbation bound (Theorem 2).  All enclosures are midpoint-radius balls (Arb through python-flint).
"""
import math
import numpy as np
from flint import arb, acb, arb_mat, acb_mat, ctx

ctx.prec = 100
PI = arb.pi()


def ball(r):
    return arb(0, r.abs_upper()) if isinstance(r, arb) else arb(0, arb(r).abs_upper())


def cball(r):
    b = ball(r)
    return acb(b, b)


# ---------- Kummer values p_k + i r_k = 1F1(b; b+1; i k pi) ------------------
def kummer_series(b, par, n=18):
    """Large-l expansion on one parity class (par=0 even, 1 odd), l>=1.
    returns lists [(coef, exponent)] for p_l and r_l, and (R, n): |rem| <= R l^-n."""
    s = b - 1; g = (b + 1).gamma() * PI ** (-b); hb = PI * b / 2
    P = [(g * hb.cos(), -b)]; Rr = [(g * hb.sin(), -b)]
    sgn = -1 if par else 1
    # -b e^{i lam} sum t_j ; t_0=-1/(i lam), t_{j+1}=-t_j (s-j)/(i lam)
    c = b * sgn       # coefficient of 1/(i lam)^(j+1) after the overall minus sign
    pr = arb(1)
    for j in range(n):
        q = c / PI ** (j + 1); m = (j + 1) % 4   # 1/i^(j+1)
        if m == 1: Rr.append((-q, arb(-(j + 1))))
        elif m == 2: P.append((-q, arb(-(j + 1))))
        elif m == 3: Rr.append((q, arb(-(j + 1))))
        else: P.append((q, arb(-(j + 1))))
        c = -c * (s - j); pr = pr * (s - j)
    rem = (b * pr).abs_upper() / PI ** n / (n - b)
    return P, Rr, rem.abs_upper(), n
class Ser:
    """sum c_i l^{e_i} + rem, |rem| <= R l^{-E} for l >= J."""
    def __init__(s, t, R, E, J): s.t, s.R, s.E, s.J = t, R, arb(E), J
    def mono(s, c, e): return Ser([(a * c, x + e) for a, x in s.t], (s.R * c).abs_upper(), s.E - e, s.J)
    def __add__(s, o):
        E = min(s.E, o.E, key=lambda x: float(x.mid())); J = arb(s.J)
        E = E.lower()
        return Ser(s.t + o.t, (s.R * J ** (E - s.E) + o.R * J ** (E - o.E)).abs_upper(), E, s.J)
    def sup(s, e=0):
        """bound of |f(l)| l^{e} at l=J, valid for all l>=J when the exponents + e are <= 0"""
        J = arb(s.J); return sum((a.abs_upper() * J ** (x + e) for a, x in s.t), s.R * J ** (e - s.E)).abs_upper()
    def __mul__(s, o):
        J = arb(s.J); ms = max((x for _, x in s.t), key=lambda x: float(x.mid())).upper(); mo = max((x for _, x in o.t), key=lambda x: float(x.mid())).upper()
        t = [(a * c, x + y) for a, x in s.t for c, y in o.t]
        E = min(s.E - mo, o.E - ms, key=lambda x: float(x.mid())).lower()
        S, O = s.sup(-ms), o.sup(-mo)
        R = s.R * O * J ** (E - s.E + mo) + o.R * S * J ** (E - o.E + ms)
        t.sort(key=lambda z: -float(z[1].mid())); u = []
        cut = float((-E).mid())
        for a, x in t:
            if float(x.mid()) < cut: R = R + a.abs_upper() * J ** (E + x)
            elif u and u[-1][1].overlaps(x) and abs(float((u[-1][1] - x).mid())) < 1e-25: u[-1] = (u[-1][0] + a, x)
            else: u.append((a, x))
        return Ser(u, R.abs_upper(), E, s.J)
    def sum(s, par, extra=0):
        """sum over l > J of class par of f(l) l^extra"""
        r = arb(0); q = arb(s.J // 2 + 1) - (arb(1) / 2 if par else 0)   # l = 2(m) or 2m-1, first l > J (J even)
        for a, x in s.t:
            e = -(x + extra); r += a * arb(2) ** (-e) * e.zeta(q)
        e = s.E - extra; r += ball(s.R * arb(2) ** (-e) * e.zeta(q)); return r
    def at(s, l):
        l = arb(l); lg = l.log(); return sum((a * (x * lg).exp() for a, x in s.t), ball(s.R * l ** (-s.E)))

def Beta(a, b): return (a.lgamma() + b.lgamma() - (a + b).lgamma()).exp()
def closed_forms(H):
    a = 2 * H; I = lambda p, q: Beta(p + 1, q + 1); one = arb(1); half = one / 2; z = arb(0)
    tr = 1 / ((2 * H + 1) * (H + 1)) - one / 6
    R2 = ((4 * H + 3) / (4 * H + 1) - 2 * Beta(2 * H + 1, 2 * H + 1)) / (4 * (2 * H + 1))
    rho2 = (1 + 2 / (2 * a + 1) - 2 * Beta(a + 1, a + 1)) / 4
    c1, c2, c3 = 1 / ((a + 1) * (a + 2)), 1 / (a + 1), 1 / (a + 2)
    rrho = half * (half + c3 - c1)
    f = lambda p, q, s: s * (I(p, q) + I(p + a, q) - I(p, q + a))
    rs = (f(a, z, half) + f(z, z, c3) - f(a + 2, z, c1) - f(one, a + 1, c2) - f(z, a + 2, c3)) / 4
    rsig = half * (half * c3 + c3 / 2 - c1 / (a + 4) - c2 * I(arb(2), a + 1) - c3 * I(one, a + 2))
    hs = R2 + 2 * rho2 / 3 + one / 9 - 4 * rs + 2 * rsig + 2 * rrho ** 2 - 4 * rrho / 3
    return tr, hs, rho2 - 2 * rrho + one / 3


class Law:
    """Law of T = Z^2/D from the (finite or infinite) pair (A, g).  Subclasses provide LG(z), dlow and lam."""
    nc_prec = 160

    def F(s, c, t, phi, del2=None):
        """Integrand tanh(tau) M(w) at tau = t + i phi; None when the tail bound is not applicable."""
        tau = acb(t, phi)
        ch = tau.cosh()
        q = ch * ch                                   # = 2 w
        r = s.LG(c * q)
        if r is None:
            return None
        L, G = r
        r0 = 1 - q * (1 - c * q * G)
        val = (-L / 2).exp() / r0.sqrt() * (tau.sinh() / ch)
        if del2 is not None:
            val *= (del2 * q / 2 / r0).exp()
        return val

    def _geom(s, t, phi):
        """(Re q, |q|, Im q) for q = cosh(t + i phi)^2, all nondecreasing in t >= 0 for 0 < phi <= pi/4."""
        C, S = (2 * t).cosh(), (2 * t).sinh()
        c2, s2 = (2 * phi).cos(), (2 * phi).sin()
        return (1 + C * c2) / 2, (C + c2) / 2, S * s2 / 2

    def _absdet2(s, c, re, ab):
        """lower bound of |det(I + z A)|^2 at Re z = c re, |z| = c ab, from the head eigenvalues (interlacing)"""
        p = arb(1)
        x, y = (2 * c * re).lower(), ((c * ab) ** 2).lower()
        for d in s.dlow:
            p *= 1 + d * (x + y * d)
        return p.lower()

    def tail_bound(s, c, phi, T, del2=None):
        """upper bound of int_T^inf |F| dt"""
        re, ab, im = s._geom(T, phi)
        if del2 is not None and not (re / ab ** 2).upper() < s.lam:
            return arb('inf')
        th = arb(0)
        x, y = 2 * c * re, (c * ab) ** 2
        for d in s.dlow:
            th += (y * d * d / (1 + d * (x + y * d))).lower()
        g = 2 * (2 * T).sinh() / ((2 * T).cosh() + (2 * phi).cos())
        B = s._absdet2(c, re, ab).sqrt().sqrt() * (s.lam * im).sqrt()
        return (1 / B / (1 + th.lower() * g / 2)).abs_upper()

    def line_bound(s, c, phi, del2=None, n=70):
        """upper bound of int_R |F(t + i phi)| dt"""
        phi = arb(phi)
        T = arb(s._tstar(c))
        tot = arb(0)
        grid = [T * (arb(i) / n) ** 2 for i in range(n + 1)]
        geo = [s._geom(t, phi) for t in grid]
        for i in range(n):
            (ra, aa, ia), (rb, ab_, ib) = geo[i], geo[i + 1]
            lo = max((1 - ab_).lower(), (s.lam * ia).lower(), key=lambda z: float(z.mid()))
            if not lo > 0:
                return arb('inf')
            tb = (((2 * grid[i + 1]).cosh() - (2 * phi).cos()) / ((2 * grid[i + 1]).cosh() + (2 * phi).cos())).sqrt()
            v = tb / lo.sqrt() / s._absdet2(c, ra, aa).sqrt().sqrt()
            if del2 is not None and not (rb / aa ** 2).upper() < s.lam:
                v *= (del2 * ab_ / 2 / lo).exp()
            tot += (grid[i + 1] - grid[i]) * v.abs_upper()
        return 2 * (tot + s.tail_bound(c, phi, T, del2))

    def _tstar(s, c):
        """float abscissa where the head determinant has reduced the integrand by about 1e-6"""
        d = np.array([float(x.mid()) for x in s.dlow])
        t = 0.5
        while t < 40:
            x = float(c) * math.cosh(t) ** 2
            if 0.25 * np.log1p((x * d) ** 2).sum() + t > 14:
                break
            t += 0.25
        return t

    def sf(s, c, delta=None, tol=1e-12, info=False, phi=None, a=None, nmax=4000):
        """enclosure of P((Z + delta)^2 > c D)"""
        old = ctx.prec
        c = arb(c)
        del2 = None
        if delta is not None and float(arb(delta).mid()) != 0:
            del2 = arb(delta) ** 2
            ctx.prec = max(old, s.nc_prec)
        try:
            if phi is None:
                phi, a = (0.39, 0.36) if del2 is None else ((0.60, 0.18) if float(del2.mid()) < 4 else (0.70, 0.08))
            phi, a = arb(phi), arb(a)
            N = s.line_bound(c, phi + a, del2) + s.line_bound(c, phi - a, del2)
            if not N.is_finite():
                return s._clip(None, info, dict(nodes=0, quad=float('inf'), trunc=float('inf'), ball=0., step=0.))
            if del2 is None:                          # |P| <= (1/pi) int |F|: settles remote cutoffs at once
                top = (N / PI).abs_upper()
                if top < tol:
                    return s._clip(arb(top / 2, top / 2), info, dict(nodes=0, quad=0., trunc=float(top), ball=0., step=0.))
            k = arb(float((2 * PI * a / (1 + N * 4 / tol).log()).lower()))
            eq = N / ((2 * PI * a / k).exp() - 1) / PI
            tot, j, et = arb(0), 0, arb('inf')
            half = arb(1) / 2
            while j < nmax:
                t = k * (j + half)
                f = s.F(c, t, phi, del2)
                if f is None or not f.is_finite():
                    break
                tot += f.imag
                j += 1
                if j % 3 == 0:
                    # nodes t_i > t: k * sum |F(t_i)| <= int_t^inf of a decreasing majorant
                    et = 2 * s.tail_bound(c, phi, t, del2) / PI
                    if et < tol / 4:
                        break
            if not et < tol / 4 and j:
                et = 2 * s.tail_bound(c, phi, k * (j - half), del2) / PI
            P = 2 * k * tot / PI
            r = P + ball(eq) + ball(et)
            return s._clip(r, info, dict(nodes=j, quad=float(eq), trunc=float(et), ball=float(P.rad()), step=float(k)))
        finally:
            ctx.prec = old

    @staticmethod
    def _clip(r, info, d):
        if r is None or not r.is_finite() or r.rad() > 0.5:
            r = arb(0.5, 0.5)                         # the trivial enclosure [0, 1]
        return (r, d) if info else r

    def quantile(s, alpha, c0, tol=1e-12, width=None):
        """c_lo < c_alpha < c_hi, proved from P(T > c_lo) > alpha > P(T > c_hi)"""
        f = lambda x: math.log(max(float(s.sf(arb(math.exp(x)), tol=tol).mid()), 1e-300) / float(alpha))
        # bracket on the log scale, then safeguarded secant steps on midpoints; only the final bracket is a proof
        x0 = math.log(c0)
        y0 = f(x0)
        st = 0.1 if y0 > 0 else -0.1
        x1 = x0 + st
        y1 = f(x1)
        while y0 * y1 > 0:
            x0, y0 = x1, y1
            st *= 1.6
            x1 = x0 + st
            y1 = f(x1)
        lo, hi = min(x0, x1), max(x0, x1)
        if abs(y0) < abs(y1):
            x0, y0, x1, y1 = x1, y1, x0, y0
        sl = (y1 - y0) / (x1 - x0)
        for _ in range(40):
            if abs(y1) < 1e-13 / float(alpha) + 1e-14:
                break
            x2 = x1 - y1 / sl
            if not lo < x2 < hi:
                x2 = (lo + hi) / 2
            y2 = f(x2)
            if y2 > 0:
                lo = max(lo, x2)
            else:
                hi = min(hi, x2)
            if x2 == x1 or y2 == y1:
                break
            sl = (y2 - y1) / (x2 - x1)
            x1, y1 = x2, y2
        q = math.exp(x1)
        al = arb(alpha) if isinstance(alpha, arb) else arb(repr(alpha))
        w = width or 3 * tol / float(alpha) / abs(sl)
        for _ in range(12):
            lo, hi = q * (1 - w), q * (1 + w)
            if s.sf(arb(lo), tol=tol) > al and s.sf(arb(hi), tol=tol) < al:
                return lo, q, hi
            w *= 4
        raise ArithmeticError("no certified bracket")


class FiniteForm(Law):
    """T = Z^2 / sum_i Y_i^2 with Cov(Y) = A (arb_mat) and Cov(Y, Z) = g, Var Z = 1."""

    def __init__(s, A, g):
        m = A.nrows()
        Am = np.array([[float(A[i, j].mid()) for j in range(m)] for i in range(m)])
        _, Q = np.linalg.eigh((Am + Am.T) / 2)
        X = arb_mat(m, m, Q.ravel().tolist())
        Xi = X.inv()
        D = Xi * A * X
        d = [D[i, i] for i in range(m)]
        s.EF = sum((D[i, j].abs_upper() ** 2 for i in range(m) for j in range(m) if i != j), arb(0)).sqrt().abs_upper()
        gm = arb_mat(1, m, g)
        al, be = gm * X, Xi * gm.transpose()
        s.m = m
        s.d = d
        s.ga = [al[0, i] * be[i, 0] for i in range(m)]
        nn = lambda v: sum((v[0, i].abs_upper() ** 2 for i in range(m)), arb(0)).sqrt()
        s.nab = nn(al) * nn(be.transpose())
        s.dlow = sorted([max((x - s.EF).lower(), arb(0), key=lambda z: float(z.mid())) for x in d], key=lambda z: -float(z.mid()))
        s.df = [float(x.mid()) for x in d]
        s.lam = (1 - sum((u / v for u, v in zip(s.ga, d)), arb(0)) - 2 * s.EF * s.nab / s.dlow[-1] ** 2).lower()
        if not s.lam > 0:
            raise ArithmeticError("conditional variance not certified positive")

    def LG(s, z):
        az = z.abs_upper()
        pr, G = acb(1), acb(0)
        for d, u in zip(s.d, s.ga):
            y = 1 / (1 + z * d)
            pr *= y
            G += u * y
        ey = az * s.EF
        if not ey < 0.01:
            return None
        zf = complex(float(z.real.mid()), float(z.imag.mid()))
        L = -pr.log()
        want = sum(math.atan2(zf.imag * d, 1 + zf.real * d) for d in s.df)
        L += acb(0, 2 * PI * round((want - float(L.imag.mid())) / (2 * math.pi)))
        return L + cball(ey ** 2 / (1 - ey)), G + cball(ey / (1 - ey) * s.nab)


class Bridge(Law):
    """T_H = Z^2 / int B~^2 for fractional Brownian motion, any 0 < H < 1 (head of 2h sine modes, all others kept)."""
    def __init__(s, H, h=32, J=512, P=8, NP=9):
        H = arb(H); s.H, s.h, s.J = H, h, J; b = 2 * H - 1; n = 2 * h
        s.lam = (2 * H * (3 - 2 * H).gamma() * (H + arb(1) / 2).gamma() / (arb(3) / 2 - H).gamma()).lower()
        tr, hs, g2 = closed_forms(H)
        p = {}; x = {}
        for k in range(1, n + 1):
            f = acb(0, k * PI).hypgeom_1f1(b, b + 1); p[k], x[k] = f.real, f.imag * k
        ser = {}
        for par in (0, 1):
            Pp, Rr, rem, N = kummer_series(b, par); ser[par] = (Ser(Pp, rem, N, J), Ser(Rr, rem, N, J).mono(arb(1), 1))
            Pl, Xl = Ser(Pp, rem, N, 2 * h), Ser(Rr, rem, N, 2 * h).mono(arb(1), 1)
            for l in range(n + 2 - par, J + 1 - par, 2): p[l], x[l] = Pl.at(l), Xl.at(l)
            if par: 
                l = n + 1; p[l], x[l] = Pl.at(l), Xl.at(l)
        cA = 4 * H / PI ** 3; cg = -2 * arb(2).sqrt() * H / PI ** 2
        diag = lambda l: 2 * H * (p[l] - (2 - 2 * H) * x[l] / (l * l * PI)) / (l * PI) ** 2
        s.blocks = []; s.s1 = tr; F2 = hs; s.trW = arb(0); s.sp = [arb(0)] * (NP + 1); s.amax = arb(0); s.t1 = arb(0); s.gt2 = g2; s.gh2 = arb(0); s.EF = arb(0)
        for par in (0, 1):
            ks = list(range(2 - par, n + 1, 2)); ls = list(range(n + 2 - par, J + 1, 2)); m = len(ks)
            A = arb_mat(m, m, [diag(k) if k == l else cA * (x[l] - x[k]) / ((k * k - l * l) * k * l) for k in ks for l in ks])
            B = arb_mat(m, len(ls), [cA * (x[l] - x[k]) / ((k * k - l * l) * k * l) for k in ks for l in ls])
            W = B * B.transpose(); g = [cg * x[k] / k ** 3 if par == 0 else arb(0) for k in ks]
            Ps, Xs = ser[par]; X2 = Xs * Xs
            # contributions of l > J to W and xi through power sums of x_l
            Jz = arb(J); one = Ser([(arb(1), arb(0))], arb(0), 60, J)
            S = [[f.sum(par, -6 - 2 * i) * Jz ** (2 * i) for i in range(2 * P - 1)] for f in (one, Xs, X2)]
            V = arb_mat(m, P, [(arb(k) / J) ** (2 * i) / k for k in ks for i in range(P)]); Vt = V.transpose()
            Mi = [V * arb_mat(P, P, [S[i][u + v] for u in range(P) for v in range(P)]) * Vt for i in (0, 1, 2)]
            kap = [(arb(k) / J) ** (2 * P) for k in ks]
            T = [[cA ** 2 * (Mi[2][i, j] - (x[ks[i]] + x[ks[j]]) * Mi[1][i, j] + x[ks[i]] * x[ks[j]] * Mi[0][i, j]) for j in range(m)] for i in range(m)]
            dg = [(T[i][i].abs_upper() / (1 - kap[i]) ** 2).sqrt() for i in range(m)]
            W = W + arb_mat(m, m, [T[i][j] + ball((kap[i] + kap[j]) * dg[i] * dg[j]) for i in range(m) for j in range(m)])
            As = Ps.mono(2 * H / PI ** 2, -2) + Xs.mono(-2 * H * (2 - 2 * H) / PI ** 3, -4)
            al = [diag(l) for l in ls]; aJ = As.sup()
            Ba = arb_mat(m, len(ls), [B[i, j] * al[j] for i in range(m) for j in range(len(ls))])
            W1 = Ba * B.transpose() + arb_mat(m, m, [ball(aJ * dg[i] * dg[j]) for i in range(m) for j in range(m)])
            pw = As * As; 
            for q in range(3, NP + 1):
                s.sp[q] += sum((a ** q for a in al), arb(0))
                if q <= 5: pw = pw * As; tl = pw.sum(par); last = tl.abs_upper()
                else: last = last * aJ; tl = ball(last)
                s.sp[q] += tl
            s.amax = max([s.amax] + [a.abs_upper() for a in al] + [aJ], key=lambda z: float(z.mid()) + float(z.rad()))
            if par == 0:
                gl = [cg * x[l] / arb(l) ** 3 for l in ls]
                xi = B * arb_mat(len(ls), 1, gl)
                # l > J:  -cA cg (x_l-x_k) x_l /(k l^4 (l^2-k^2))
                extra = []
                for i, k in enumerate(ks):
                    t = sum((k ** (2 * u) * arb(J) ** (-2 * u) * (S[2][u] - x[k] * S[1][u]) for u in range(P)), arb(0)) / k * (-cA * cg)
                    extra.append(t + ball(kap[i] * dg[i] * (cg ** 2 * S[2][0]).abs_upper().sqrt()))
                xi = [xi[i, 0] + extra[i] for i in range(m)]
                x1 = Ba * arb_mat(len(ls), 1, gl); gJ = (cg ** 2 * S[2][0]).abs_upper().sqrt()
                x1 = [x1[i, 0] + ball(aJ * dg[i] * gJ) for i in range(m)]
                s.t1 = sum((a * a * c for a, c in zip(gl, al)), arb(0)) + (X2.mono(cg ** 2, -6) * As).sum(0)
                s.gh2 = sum((a * a for a in g), arb(0)); s.gt2 = g2 - s.gh2
            Am = np.array([[float(A[i, j].mid()) for j in range(m)] for i in range(m)]); d0, Q = np.linalg.eigh(Am)
            X = arb_mat(m, m, Q.ravel().tolist()); Xi = X.inv(); D = Xi * A * X; Wt = Xi * W * X; Wt1 = Xi * W1 * X
            d = [D[i, i] for i in range(m)]
            EF = sum((D[i, j].abs_upper() ** 2 for i in range(m) for j in range(m) if i != j), arb(0)).sqrt()
            s.EF = (s.EF + EF).abs_upper()
            trA = sum((A[i, i] for i in range(m)), arb(0)); s.s1 -= trA
            tW = sum((W[i, i] for i in range(m)), arb(0)); s.trW += tW
            F2 -= sum((A[i, j] ** 2 for i in range(m) for j in range(m)), arb(0)) + 2 * tW
            blk = dict(d=d, w=[Wt[i, i] for i in range(m)], w1=[Wt1[i, i] for i in range(m)], W=Wt, W1=Wt1, Wn=sum((Wt[i, j].abs_upper() ** 2 for i in range(m) for j in range(m)), arb(0)).sqrt())
            if par == 0:
                gm = arb_mat(1, m, g); al_ = gm * X; be = Xi * gm.transpose(); xa = arb_mat(1, m, xi) * X; xb = arb_mat(1, m, x1) * X
                blk.update(al=[al_[0, i] for i in range(m)], be=[be[i, 0] for i in range(m)], ga=[al_[0, i] * be[i, 0] for i in range(m)], xg=[xa[0, i] * be[i, 0] for i in range(m)], xg1=[xb[0, i] * be[i, 0] for i in range(m)])
                nn = lambda v: sum((v[0, i].abs_upper() ** 2 for i in range(m)), arb(0)).sqrt()
                s.nal, s.nbe, s.nxa, s.nxb = nn(al_), nn(be.transpose()), nn(xa), nn(xb)
            s.blocks.append(blk)
        s.F2 = F2
        for B in s.blocks:
            rows = [B[q] for q in ('w', 'w1', 'ga', 'xg', 'xg1') if q in B]
            B['C'] = acb_mat(len(rows), len(B['d']), [t for r in rows for t in r]); B['Wc'], B['W1c'] = acb_mat(B['W']), acb_mat(B['W1'])
        s.O2 = None
        # diag square sum of the tail, for ||O||
        sq = arb(0)
        for par in (0, 1):
            Ps, Xs = ser[par]; As = Ps.mono(2 * H / PI ** 2, -2) + Xs.mono(-2 * H * (2 - 2 * H) / PI ** 3, -4)
            sq += sum((diag(l) ** 2 for l in range(n + 2 - par, J + 1, 2)), arb(0)) + (As * As).sum(par)
        s.O = (F2 - sq).abs_upper().sqrt(); s.om = s.trW.abs_upper(); s.NP = NP
        s.df = sorted([float(a.mid()) for B_ in s.blocks for a in B_['d']], reverse=True)
        s.dlow = sorted([(a - s.EF).lower() for B_ in s.blocks for a in B_['d']], key=lambda z: -float(z.mid()))

    def LG(s, z):
        az = z.abs_upper(); one = arb(1); pr = acb(1); tw = acb(0); Gs = acb(0); xg = acb(0); arg = 0.0; zf = complex(z.mid()) if False else complex(float(z.real.mid()), float(z.imag.mid()))
        zz = z * z; tw1 = acb(0); xg1 = acb(0)
        for B in s.blocks:
            f = [1 / (1 + z * d) for d in B['d']]
            for y in f: pr *= y
            m = len(f); R = B['C'] * acb_mat(m, 1, f); tw += R[0, 0]; tw1 += R[1, 0]
            if 'ga' in B:
                Gs, xg, xg1 = R[2, 0], R[3, 0], R[4, 0]
                vt = acb_mat(1, m, [a * y for a, y in zip(B['al'], f)]); v = acb_mat(m, 1, [a * y for a, y in zip(B['be'], f)])
                gWg = (vt * (B['Wc'] * v))[0, 0]; gW1g = (vt * (B['W1c'] * v))[0, 0]
        ser = acb(0); pw = zz
        for q in range(3, s.NP + 1): pw *= z; ser += (pw if q % 2 else -pw) * s.sp[q] / q
        ga = az * s.amax; y = az * (s.O + az * s.om); ey = az * s.EF
        if not (ga < 0.9 and y < 0.5 and ey < 0.01): return None
        eL = az ** (s.NP + 1) * s.amax * s.sp[s.NP].abs_upper() / ((s.NP + 1) * (1 - ga)) + az ** 2 * ga ** 2 * s.om + az ** 2 / 2 * (2 * ga * s.O ** 2 + 2 * az * s.O * s.om + az ** 2 * s.om ** 2) + y ** 3 / (3 * (1 - y))
        eL += ey ** 2 / (1 - ey)                       # head similarity residual (zero diagonal)
        eL += az ** 2 * ey / (1 - ey) * (1 + ga) * sum((B['Wn'] for B in s.blocks), arb(0))
        L = -pr.log() + z * s.s1 - zz * s.F2 / 2 + ser - zz * tw + zz * z * tw1
        # branch: L_head = -log(prod) + 2 pi i m, fixed by the float sum of arguments
        want = sum(math.atan2(zf.imag * d, 1 + zf.real * d) for d in s.df); have = float((-pr.log()).imag.mid()); L += acb(0, 2 * PI * round((want - have) / (2 * math.pi)))
        gt = s.gt2.abs_upper().sqrt(); so = s.om.sqrt(); gh = s.gh2.abs_upper().sqrt()
        eG = az ** 2 * s.amax * s.t1.abs_upper() + 2 * az * ga ** 2 * gt * so * gh + az ** 2 * ga ** 2 * s.om * gh ** 2 + (gt + az * so * gh) ** 2 * y / (1 - y)
        eG += ey / (1 - ey) * (s.nal * s.nbe + 2 * az * (s.nxa + az * s.nxb) * s.nbe + 3 * (1 + ga) * az ** 2 * s.nal * s.nbe * s.blocks[0]['Wn'])
        G = Gs + s.gt2 - z * s.t1 - 2 * z * xg + zz * gWg + 2 * zz * xg1 - zz * z * gW1g
        return L + cball(eL), G + cball(eG)
