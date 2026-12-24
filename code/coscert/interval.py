"""Confidence interval for the mean when the memory H is unknown, and the length no valid interval can beat on average.

Data: Y = (n^{1/2} xbar, v), v = first q orthonormal cosine (DCT-II) coefficients.  For a Gaussian model with covariance S
of Y (up to scale) put  beta = S_vv^{-1} S_v0,  omega = Var(Y0 | v),  R = v' S_vv^{-1} v.  The scale-invariant densities are

    f(y0, v) = omega^{-1/2} |S_vv|^{-1/2} (R + (y0 - beta'v)^2/omega)^{-(q+1)/2}     (a Student density in y0),
    h(v)     = |S_vv|^{-1/2} R^{-(q+1)/2}                                             (f integrated over a flat mean).

The set  C(y) = {mu : sum_j exp(l_j) f_j(y0 - n^{1/2} mu, v) >= mean_i h_i(v)}  has the smallest average expected length (in
units of sd(xbar), averaged over the models i) among all sets with the same weighted coverage (Pratt 1961; Mueller and
Norets 2016).  The weights l_j are iterated until the coverage is at least the nominal one at every model of the grid
(Elliott, Mueller and Watson 2015).  h does not depend on mu and f_j tends to zero, so C(y) is bounded for every sample.
Everything here is Monte Carlo; nothing in this module is a certificate."""
import math
import numpy as np
from scipy.special import logsumexp
from scipy.linalg import solve_triangular



def memory_grid(hbar):
    """grid of H in [1/2, hbar] with step 0.025 (end point included)"""
    hs = [round(.5 + .025 * i, 3) for i in range(int(round((hbar - .5) / .025, 6)) + 1)]
    return hs if abs(hs[-1] - hbar) < 1e-9 else hs + [hbar]


def design(n, q):
    t = np.arange(1, n + 1)
    C = math.sqrt(2 / n) * np.cos(math.pi * np.outer(t - .5, np.arange(q + 1)) / n)
    C[:, 0] = 1 / math.sqrt(n)
    return C


def limit_cov(H, q):
    """closed cosine Gram matrix: covariance of (B_H(1), cosine coefficients) in the limit"""
    from coscert.gram import Gram
    from flint import arb
    G = Gram(arb(repr(H)), q)
    return np.array([[float(G.G(i, j).mid()) for j in range(q + 1)] for i in range(q + 1)])


class MeanInterval:
    """covs: covariances of Y at the memory levels comp, each with var(Y0) = 1, so that lengths are in units of sd(xbar)"""

    def __init__(self, covs, comp, lognull=None):
        self.S, self.comp, self.q, self.ll = covs, comp, covs[0].shape[0] - 1, lognull
        self.P = []
        for S in covs:
            L = np.linalg.cholesky(S[1:, 1:])
            Li = solve_triangular(L, np.eye(self.q), lower=True)
            b = Li.T @ (Li @ S[1:, 0])
            self.P.append((Li.T, b, 1 - S[0, 1:] @ b, -np.log(np.diag(L)).sum()))
        self.om = np.array([p[2] for p in self.P])[:, None]
        self.ld = np.array([p[3] for p in self.P])[:, None]

    def parts(self, V):
        """(m_j, omega_j R_j, constant term of log f_j, log h) for the rows of V = (first q coefficients)"""
        m = np.array([V @ p[1] for p in self.P])
        R = np.array([np.square(V @ p[0]).sum(1) for p in self.P])
        lf = self.ld - .5 * np.log(self.om) - (self.q + 1) / 2 * np.log(R)
        lh = logsumexp(self.ld - (self.q + 1) / 2 * np.log(R), axis=0) - math.log(len(R))
        return m, self.om * R, lf, lh

    def excess(self, parts, y0):
        """log mean density minus log weighted null density at y0; mu is rejected iff it is positive"""
        m, s, lf, lh = parts
        return lh - logsumexp(self.ll[:, None] + lf - (self.q + 1) / 2 * np.log1p((y0 - m) ** 2 / s), axis=0)

    def bounds(self, parts, n_grid=81, it=30):
        """(lower, upper) limits of n^{1/2}(xbar - mu): end points of the smallest interval containing the accepted set, by a
        scan of the mixture followed by bisection; an empty set is replaced by the point where the mixture is largest"""
        m, s, lf, lh = parts
        c = m.mean(0)
        w = np.sqrt(s.max(0) / self.q)
        u = np.sinh(np.linspace(-1, 1, n_grid) * math.asinh(60.))
        F = np.array([self.excess(parts, c + w * t) for t in u])
        assert (F[0] > 0).all() and (F[-1] > 0).all()
        ok = F <= 0
        empty = ~ok.any(0)
        i0 = np.where(empty, F.argmin(0), ok.argmax(0))
        i1 = np.where(empty, F.argmin(0), n_grid - 1 - ok[::-1].argmax(0))
        out = []
        for i, d in ((i0, -1), (i1, 1)):
            a, b = c + w * u[i], c + w * u[i + d]        # a accepted, b rejected
            for _ in range(it):
                z = (a + b) / 2
                r = self.excess(parts, z) > 0
                a, b = np.where(r, a, z), np.where(r, z, b)
            out.append(np.where(empty, c + w * u[i], (a + b) / 2))
        return out[0], out[1], empty

    def draws(self, j, N, rng):
        return rng.standard_normal((N, self.q + 1)) @ np.linalg.cholesky(self.S[j]).T

    def fit(self, alpha, N, seed):
        """weights with rejection rate <= alpha at every model (equality on the support)"""
        J, R = len(self.comp), []
        for j in range(J):
            Y = self.draws(j, N, np.random.default_rng([seed, j]))
            m, s, lf, lh = self.parts(Y[:, 1:])
            R.append(np.exp(np.clip(lf - (self.q + 1) / 2 * np.log1p((Y[:, 0] - m) ** 2 / s) - lh, -200, 60)).T.astype(np.float32))
        R = np.concatenate(R)
        ll = np.full(J, -2. - math.log(J))
        for it in range(1200):
            rp = (R @ np.exp(ll).astype(np.float32) < 1).reshape(J, N).mean(1)
            ll += (3. if it < 600 else 1. if it < 900 else .3) * (rp - alpha) / alpha * .05
        self.ll = ll
        return rp

    def _null(self, j, N, rng, batch=50000):
        out = []
        for k in range(0, N, batch):
            Y = self.draws(j, min(batch, N - k), rng)
            out.append(self.excess(self.parts(Y[:, 1:]), Y[:, 0]))
        return np.concatenate(out)

    def calibrate(self, alpha, N, seed):
        """common shift of the weights: the largest rejection rate over the grid, on N fresh draws per model, equals alpha.
        Returns the further shift, never negative, after which only the weighted average rejection rate on the same draws equals
        alpha: the set with that shift attains the lower bound, so the interval is never shorter than its bound"""
        J = len(self.comp)
        s0 = np.array([self._null(j, N, np.random.default_rng([seed, 3, j])) for j in range(J)])
        c = float(np.quantile(s0, 1 - alpha, axis=1).max())
        self.ll = self.ll + c                                  # adding c to the weights lowers every excess by c
        x, w = s0.ravel() - c, np.repeat(self.weights() / N, N)
        o = np.argsort(-x)
        cut = float(x[o[np.searchsorted(np.cumsum(w[o]), alpha)]])
        assert cut < 1e-3
        return min(cut, 0.)

    def weights(self):
        return np.exp(self.ll - logsumexp(self.ll))

    def evaluate(self, alpha, N, NL, seed, cut):
        """on draws independent of the calibration: rejection rate at every model (N draws); mean length of the interval and of
        the set that attains the bound, and the share of empty sets (the same NL draws for all three)"""
        nc, L, B, E, SL, SR = [], [], [], [], [], []
        for j in range(len(self.comp)):
            nc.append((self._null(j, N, np.random.default_rng([seed, 1, j])) > 0).mean())
            p = self.parts(self.draws(j, NL, np.random.default_rng([seed, 2, j]))[:, 1:])
            a, b, e = self.bounds(p)
            self.ll = self.ll + cut
            c, d, _ = self.bounds(p)
            self.ll = self.ll - cut
            L.append((b - a).mean())
            B.append((d - c).mean())
            E.append(e.mean())
            SL.append((b - a).std() / math.sqrt(NL))
        return tuple(map(np.array, (nc, L, B, E, SL)))


def load_interval(path):
    """interval with stored weights (results/E5_interval_<q>_<Hbar>.json)"""
    import json
    w = json.load(open(path))
    return MeanInterval([limit_cov(H, w["q"]) for H in w["H"]], w["H"], np.array(w["lognull"]))


def confidence_interval(x, T):
    """95% interval for the mean of the sample x"""
    x = np.asarray(x, float)
    n = len(x)
    Y = x @ design(n, T.q)
    lo, hi, _ = T.bounds(T.parts(Y[None, 1:]))
    return (Y[0] - hi[0]) / math.sqrt(n), (Y[0] - lo[0]) / math.sqrt(n)
