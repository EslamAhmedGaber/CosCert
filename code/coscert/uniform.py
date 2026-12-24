"""Critical-value functions of T_H that are certified at every real H in [1/2, 1) (Theorem 4 of the paper).

c_p(H) = exp(sum_m a_m T_m(4H-3)) / (1-H).  The size H -> P_H(T > c_p(H)) is replaced by the finite analytic function
f_K(H) (a K-node sum with the 2h x 2h head determinant and three closed tail traces), and

  sup |P_H(T > c_p(H)) - alpha|  <=  sum_m |gamma_m|  +  4 M rho^(1-N)/(rho-1)  +  sup_H |f_K(H) - P_H(T > c_p(H))|,

gamma_m = Chebyshev coefficients of the N-point interpolant of f_K - alpha, M = bound of |f_K - alpha| on the Bernstein
ellipse E_rho of [1/2, 1] (complex balls + argument principle), last term = `discrepancy` (real balls)."""
import math
import numpy as np
from .law import Law, arb, acb, arb_mat, acb_mat, ctx, PI, ball, cball

I_ = acb(0, 1)
KSTEP, PHI, AHALF = 0.078, 0.39, 0.36
KNODES = {'0.800': 47, '0.900': 42, '0.950': 40, '0.975': 38, '0.980': 37, '0.990': 35}


def kser(b, par, n=12):
    """[(coef, exponent)] of the truncated large-l expansions of p_l and x_l = l r_l on one parity class"""
    s = b - 1
    g = (b + 1).gamma() * (-(b * acb(PI).log())).exp()
    hb = b * PI / 2
    P, X, c = [(g * hb.cos(), -b)], [(g * hb.sin(), 1 - b)], b * (-1 if par else 1)
    for j in range(n):
        q, m, e = c / PI ** (j + 1), (j + 1) % 4, acb(-(j + 1))
        if m == 1:
            X.append((-q, e + 1))
        elif m == 2:
            P.append((-q, e))
        elif m == 3:
            X.append((q, e + 1))
        else:
            P.append((q, e))
        c = -c * (s - j)
    return P, X


def psum(T, a):
    """sum of c l^e over l = 2(a + m), m >= 0"""
    r, l2 = acb(0), acb(2).log()
    for c, e in T:
        r += c * (e * l2).exp() * (-e).zeta(acb(a))
    return r


def mul(A, B, keep):
    T = [(a * c, e + f) for a, e in A for c, f in B]
    T.sort(key=lambda t: -float(t[1].real.mid()))
    return T[:keep]


class TaylorB:
    """p_k(b), x_k(b) = k r_k(b), k <= n, as Taylor polynomials in b - b0 with rigorous remainders on a ball of b"""

    def __init__(s, b, n):
        b0 = acb(b.real.mid(), b.imag.mid())
        s.db = b - b0
        rb = s.db.abs_upper()
        sg = (b0.real + 1).lower()
        NP, R, JT = 8, arb(1) / 64, 4
        old, ctx.prec = ctx.prec, 140
        pts = [R * acb(0, 2 * PI * i / NP).exp() for i in range(NP)]
        wr = [[acb(0, -2 * PI * i * j / NP).exp() / NP / R ** j for i in range(NP)] for j in range(JT + 1)]
        al = (R / sg) ** NP
        al = al / (1 - al)
        s.P, s.X = {}, {}
        for k in range(1, n + 1):
            c = []
            for sgn in (1, -1):
                z = sgn * k * PI * I_
                v = [z.hypgeom_1f1(b0 + u, b0 + u + 1) for u in pts]
                c.append([sum((a * f for a, f in zip(wr[j], v)), acb(0)) + cball(k * PI / sg ** (j + 1) * al) for j in range(JT + 1)])
            s.P[k] = [(u + v) / 2 for u, v in zip(*c)]
            s.X[k] = [k * (u - v) / (2 * I_) for u, v in zip(*c)]
        ctx.prec = old
        s.rem = PI * rb ** (JT + 1) / sg ** (JT + 2) / (1 - rb / sg)

    def ev(s, co, e):
        r = acb(0)
        for t in co[::-1]:
            r = r * s.db + t
        return r + cball(e)

    def p(s, k):
        return s.ev(s.P[k], s.rem * k)

    def x(s, k):
        return s.ev(s.X[k], s.rem * k * k)

    def dx(s, k, l):
        return s.ev([u - v for u, v in zip(s.X[l], s.X[k])], s.rem * (k * k + l * l))


class Head:
    """A(H)/H on the head modes for a complex ball of H, diagonalised at the centre; closed tail traces s1, s2, s3"""

    def __init__(s, H, h):
        n = 2 * h
        s.H, s.h = H, h
        b = 2 * H - 1
        T = TaylorB(b, n)
        s.blocks, s.s1, s.s2, s.s3 = [], acb(0), acb(0), acb(0)
        for par in (0, 1):
            ks = list(range(2 - par, n + 1, 2))
            m = len(ks)
            A = acb_mat(m, m, [2 / PI ** 2 * (T.p(k) - (1 - b) * T.x(k) / (k * k * PI)) / (k * k) if k == l
                               else 4 / PI ** 3 * T.dx(k, l) / ((k * k - l * l) * k * l) for k in ks for l in ks])
            Am = np.array([[complex(float(A[i, j].real.mid()), float(A[i, j].imag.mid())) for j in range(m)] for i in range(m)])
            _, Q = np.linalg.eig(Am)
            X = acb_mat(m, m, [acb(float(z.real), float(z.imag)) for z in Q.ravel()])
            Xi = X.inv()
            D = Xi * A * X
            B = dict(m=m, d=[D[i, i] for i in range(m)],
                     e2=[sum((D[i, j].abs_upper() ** 2 for j in range(m) if j != i), arb(0)) for i in range(m)])
            if par == 0:
                gm = acb_mat(1, m, [-2 * arb(2).sqrt() / PI ** 2 * T.x(k) / k ** 3 for k in ks])
                al, be = gm * X, Xi * gm.transpose()
                B['ga'] = [al[0, i] * be[i, 0] for i in range(m)]
                B['nal'] = sum((al[0, i].abs_upper() ** 2 for i in range(m)), arb(0)).sqrt()
                B['nbe'] = [be[i, 0].abs_upper() ** 2 for i in range(m)]
            s.blocks.append(B)
            Pp, Xs = kser(b, par)
            a = arb(h + 1) - (arb(1) / 2 if par else 0)
            As = [(c * 2 / PI ** 2, e - 2) for c, e in Pp] + [(-c * 2 * (1 - b) / PI ** 3, e - 4) for c, e in Xs]
            A2 = mul(As, As, 6)
            s.s1 += psum(As, a)
            s.s2 += psum(A2, a)
            s.s3 += psum(mul(A2, As, 4), a)
            if par == 0:
                s.sg = psum([(c * 8 / PI ** 4, e - 6) for c, e in mul(Xs, Xs, 6)], a)

    def F(s, c, q, w):
        """(log head determinant, r0, w, tail series) at z = c q; None if some ball is not separated from zero"""
        z = c * q * s.H
        az = z.abs_upper()
        ld, G, y2 = acb(0), acb(0), arb(0)
        for B in s.blocks:
            g = [1 + z * d for d in B['d']]
            if not all(t.abs_lower() > 0 and (t.real > 0 or t.imag > 0 or t.imag < 0) for t in g):
                return None
            for t in g:
                ld += t.log()                     # sum of principal logarithms; its exponential is the determinant
            f = [1 / t for t in g]
            fa = [t.abs_upper() ** 2 for t in f]
            yb = az ** 2 * sum((u * e for u, e in zip(fa, B['e2'])), arb(0))
            y2 += yb
            if 'ga' in B:
                for t, u in zip(f, B['ga']):
                    G += t * u
                yb = yb.abs_upper().sqrt()
                if not yb < 0.9:
                    return None
                G += cball(B['nal'] * sum((u * t for u, t in zip(fa, B['nbe'])), arb(0)).sqrt() * yb / (1 - yb))
        y = y2.abs_upper().sqrt()
        if not y < 0.9:
            return None
        ld += cball(y * y / 2 / (1 - y))
        r0 = 1 - q * (1 - z * s.H * (G + s.sg))
        if not (r0.abs_lower() > 0 and ld.is_finite() and ld.imag.rad() < 1.5):
            return None
        L = z * s.s1 - z * z * s.s2 / 2 + z * z * z * s.s3 / 3
        return ld, r0, w, L


class Surface:
    def __init__(s, coef):
        """coef: decimal strings of the Chebyshev coefficients of log((1-H) c_p(H)) in 4H-3"""
        s.a = [arb(x) for x in coef]

    def __call__(s, H):
        x = 4 * H - 3
        b1 = b2 = acb(0) if isinstance(H, acb) else arb(0)
        for a in s.a[:0:-1]:
            b1, b2 = 2 * x * b1 - b2 + a, b1
        return (x * b1 - b2 + s.a[0]).exp() / (1 - H)


def quad_nodes(K):
    out = []
    for j in range(K):
        tau = acb(arb(repr(KSTEP)) * (2 * j + 1) / 2, arb(repr(PHI)))
        ch = tau.cosh()
        out.append((ch * ch, tau.sinh() / ch))
    return out


def fK_real(H, coef, h, K):
    """ball for f_K(H) at a real (exact) H"""
    S = Head(acb(H), h)
    c = Surface(coef)(acb(H))
    tot = arb(0)
    for q, w in quad_nodes(K):
        ld, r0, w, L = S.F(c, q, w)                # Re(c q) > 0: every factor has argument in (-pi/2, pi/2)
        tot += (w * (-(ld + L) / 2).exp() / r0.sqrt()).imag
    return 2 * arb(repr(KSTEP)) * tot / PI


def arc(coefs, Ks, h, rho, t0, t1):
    """arc {theta/pi in [t0, t1]} of the upper half of E_rho: for each level None, or (bound of |f_K|, centre arguments)"""
    ctx.prec = 64
    ae, be = (arb(rho) + 1 / arb(rho)) / 8, (arb(rho) - 1 / arb(rho)) / 8
    th = PI * (arb(t0) + arb(t1)) / 2 + arb(0, (t1 - t0) * 1.5707964 * 1.000001)
    H = acb(arb(3) / 4 + ae * th.cos(), be * th.sin())
    S = Head(H, h)
    row = []
    for coef, K in zip(coefs, Ks):
        if coef is None:
            row.append(None)
            continue
        c = Surface(coef)(H)
        tot, arg = arb(0), []
        for q, w in quad_nodes(K):
            for qq, ww in ((q, w), (q.conjugate(), -w.conjugate())):
                r = S.F(c, qq, ww)
                if r is None:
                    break
                ld, r0, ww, L = r
                ce = acb(r0.real.mid(), r0.imag.mid())
                if not (r0 / ce).real > 0:
                    r = None
                    break
                tot += ww.abs_upper() * ((-(ld + L).real).exp() / r0.abs_lower()).sqrt()
                a1 = float(ld.imag.mid())
                arg += [a1, a1 + math.atan2(float(ce.imag), float(ce.real))]   # arguments of D and D r0 at the centre
            if r is None:
                break
        row.append(None if r is None else (float((tot * arb(repr(KSTEP)) / PI).abs_upper()), arg))
    return row


def cover(coefs, Ks, h, rho, t0, t1, parts):
    """adaptive cover of [t0, t1]; returns, per level, an ordered list (t0, t1, bound, args)"""
    out = [[] for _ in coefs]

    def rec(a, b, cs, depth):
        if depth > 9:
            raise ArithmeticError("cover failed")
        r = arc(cs, Ks, h, rho, a, b)
        todo = [c if (c is not None and v is None) else None for c, v in zip(cs, r)]
        for i, v in enumerate(r):
            if v is not None:
                out[i].append((a, b) + v)
        if any(c is not None for c in todo):
            m = (a + b) / 2
            rec(a, m, todo, depth + 1)
            rec(m, b, todo, depth + 1)
    for i in range(parts):
        rec(t0 + (t1 - t0) * i / parts, t0 + (t1 - t0) * (i + 1) / parts, list(coefs), 0)
    for o in out:
        o.sort()
    return out


def winding(arcs):
    """largest |winding number| of D and D r0 over the nodes, along the closed boundary of E_rho.  Consecutive arcs share a
    point and each enclosure lies in an open half-plane around its centre, so principal differences add up correctly.
    The lower half is the mirror image: D_j(conj H) = conj D_{-j}(H)."""
    A = np.array([a[3] for a in arcs]).reshape(len(arcs), -1, 2, 2)      # arc, node, (+t, -t), (D, D r0)
    up, lo = A[:, :, 0], -A[::-1, :, 1]
    loop = np.concatenate([up, lo, up[:1]])
    d = np.diff(loop, axis=0)
    d = (d + math.pi) % (2 * math.pi) - math.pi
    return float(np.abs(d.sum(0)).max() / (2 * math.pi))


# ------------------------------------------------------------------ sup over real H of |f_K(H) - P_H(T > c(H))|
class _Env(Law):
    """uniform lower eigenvalue bounds lambda_k(K_br) >= c_H (k pi)^(-1-2H) / (1 - cos(pi H)) on an interval of H >= 1/2"""

    def __init__(s, H, n=64):
        cH = (2 * H + 1).gamma() * (PI * (1 - H)).sin()
        cH = cH / (1 - (PI * H).cos())
        s.dlow = [(cH * (k * PI) ** (-1 - 2 * H)).lower() for k in range(1, n + 1)]
        s.lam = (2 * H * (3 - 2 * H).gamma() * (H + arb(1) / 2).gamma() / (arb(3) / 2 - H).gamma()).lower()


def discrepancy(lo, hi, coefs, Ks, h):
    """upper bounds, one per level, of sup_{lo <= H <= hi} |f_K(H) - P_H(T > c(H))|  (1/2 <= lo < hi < 1)"""
    ctx.prec = 100
    lo, hi = arb(lo), arb(hi)
    H = (lo + hi) / 2 + arb(0, ((hi - lo) / 2).abs_upper())
    if not H.lower() >= arb('0.4999'):
        raise ValueError
    n = 2 * h
    b = (2 * H - 1).abs_upper().union(arb(0)) if (2 * H - 1).contains(0) else 2 * H - 1
    om = 1 - H
    T = TaylorB(acb(2 * H - 1), n)
    X = {k: T.x(k).real for k in range(n - 1, n + 1)}
    DX = {k: T.dx(k, n - (k % 2)).real.abs_upper() for k in range(1, n + 1)}
    # |x_l - x_m| <= 2(1-H) [C l^(1-b) log(l/m) + c3],  l > m >= n-1 of the same parity (large-l expansion of Lemma 1)
    C = ((b + 1).gamma() * PI ** (-b) * (PI * b / 2).sin()).abs_upper()
    m0 = arb(n - 1)
    pr, c3, N = arb(1), arb(0), 14
    for j in range(1, N + 1):
        pr *= (j + 1)                               # |b-2|...|b-j-1| <= (j+1)!
        c3 += pr / (PI ** (j + 1) * m0 ** j)
    c3 = (2 * c3 + 2 * pr * (N + 1) / (PI * m0) ** N).abs_upper()
    cA, L0 = 4 / PI ** 3, 600
    pow_ = {l: arb(l) ** (1 - b) for l in range(n + 1, L0 + 1)}
    up = lambda l: (2 * om * (C * pow_[l] * (arb(l) / (n - (l % 2))).log() + c3)).abs_upper()
    U = {l: up(l) for l in pow_}
    om2 = arb(0)
    for l in U:
        w = arb(1) / l ** 2
        s_ = arb(0)
        for k in range(2 - l % 2, n + 1, 2):
            t = (U[l] + DX[k]) / (k * (l * l - k * k))
            s_ += t * t
        om2 += s_ * w
    # l > L0: x_l - x_m bounded with log(l/m) <= sqrt(l/m); l^2-k^2 >= l^2 (1-(n/L0)^2)
    r2 = (1 - (arb(n) / L0) ** 2) ** 2
    Dm = max(DX.values(), key=lambda z: float(z.mid()))
    e1 = 2 * om * C * L0 ** (1 - b) * (arb(L0) / m0).sqrt() + 2 * om * c3 + Dm
    om2 += 2 * e1 ** 2 / r2 * (PI ** 2 / 6) * arb(L0) ** (-5)      # sum_{l>L0} l^{-6} (l/L0)^{3} <= L0^{-5}/2, both parities
    omega = (cA ** 2 * om2).abs_upper()
    # k, l > n:  |A_kl|/H <= cA 2(1-H)(C l^{-b} + 2 c3')/(k^2 (l+k)),  c3' from l^{-j}-k^{-j}
    c3b = arb(0)
    pr = arb(1)
    for j in range(1, N + 1):
        pr *= (j + 1)
        c3b += pr * j / (PI ** (j + 1) * m0 ** j)
    co = cA * 2 * om * (C * m0 ** (-b) + 2 * c3b / m0 + 2 * pr * (N + 1) * m0 / (PI * m0) ** N)
    O2 = (2 * co ** 2 / 4 * (arb(5).zeta(arb(n + 1)))).abs_upper()
    O = O2.sqrt()
    # diagonal tail, g tail
    pl = ((b + 1).gamma() * PI ** (-b) * (PI * om).sin() * arb(n + 1) ** (-b)).abs_upper() + 4 * om / (PI * (n + 1)) ** 2
    amax = (2 / PI ** 2 * pl / (n + 1) ** 2).abs_upper()
    s1 = (amax * (n + 1) ** 2 / n).abs_upper()                       # sum_{l>n} a_l <= amax (n+1)^2 sum l^-2
    gt2 = 8 / PI ** 4 * sum((((U[l] + X[n].abs_upper()) ** 2 / arb(l) ** 6) for l in U if l % 2 == 0), arb(0))
    gt2 += 8 / PI ** 4 * (e1 + X[n].abs_upper()) ** 2 * arb(L0) ** (-5)
    gt = gt2.abs_upper().sqrt()
    gh = (8 / PI ** 4 * sum((T.x(k).real.abs_upper() ** 2 / arb(k) ** 6 for k in range(2, n + 1, 2)), arb(0))).sqrt()
    S = Head(acb(H), h)
    env = _Env(H, n)
    # the computed head enclosures give a second family of lower bounds; keep the better one mode by mode
    ef = sum((e for B in S.blocks for e in B['e2']), arb(0)).sqrt()
    d2 = sorted([((d.real.lower() - ef) * H).lower() for B in S.blocks for d in B['d']], key=lambda z: -float(z.mid()))
    env.dlow = [max(u, v, key=lambda z: float(z.mid())) for u, v in zip(env.dlow, d2)]
    phi, a, ks = arb(repr(PHI)), arb(repr(AHALF)), arb(repr(KSTEP))
    out = []
    for coef, K in zip(coefs, Ks):
        c = Surface(coef)(H)
        c = arb(c)
        N_ = env.line_bound(c, phi + a) + env.line_bound(c, phi - a)
        quad = N_ / ((2 * PI * a / ks).exp() - 1) / PI
        trunc = 2 * env.tail_bound(c, phi, ks * (K - arb(1) / 2)) / PI
        tot = arb(0)
        for q, w in quad_nodes(K):
            r = S.F(acb(c), q, w)
            if r is None:
                raise ArithmeticError("interval too wide")
            ld, r0, w, L = r
            Fa = (w.abs_upper() * (-(ld + L).real / 2).exp() / r0.abs_lower().sqrt()).abs_upper()
            z = (c * H * q.abs_upper()).abs_upper()
            ga = z * amax
            y = z * (O + z * omega)
            dL = z ** 2 * omega + y ** 2 / 2 + y ** 3 / (3 * (1 - y)) + z ** 3 * amax ** 3 * z * s1 / (4 * (1 - ga))
            so = omega.sqrt()
            dG = 2 * z * gt * so * gh + z ** 2 * omega * gh ** 2 + (gt + z * so * gh) ** 2 * (ga + y / (1 - y))
            dr = (q.abs_upper() * z * H * dG) / r0.abs_lower()
            if not (y < 0.5 and ga < 0.5 and dr < 0.5):
                raise ArithmeticError("perturbation too large")
            rel = (dL / 2).exp() / (1 - dr).sqrt() - 1
            tot += Fa * rel.abs_upper()
        out.append((float((2 * ks * tot / PI).abs_upper()), float(quad.abs_upper()), float(trunc.abs_upper())))
    return out
