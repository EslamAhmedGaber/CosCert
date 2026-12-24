"""Ready-to-use functions.

    from coscert.api import cutoff, test_mean, mean_interval
    cutoff(0.8)                      5% critical value of the self-normalised statistic at H = 0.8, formula (12) of the paper
    test_mean(x, mu0, H=0.8)         statistic, cutoff and certified limit p-value, memory known
    mean_interval(x, Hbar=0.95)      95% interval for the mean when only H <= Hbar is known (simulated calibration)
"""
import math, os
import numpy as np
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results")
# coefficients a_{p,m} of c_p(H) = exp(sum_m a_{p,m} cos(m theta))/(1-H), cos(theta) = 4H-3; |size - (1-p)| <= 3.4e-8 for 1/2 <= H <= 1-1e-6
COEF = {
    0.8: (2.4737797208, 0.4420590380, -0.0145401469, 0.0012176992, -0.0000734796, 0.0000059811, -0.0000004628, 0.0000000398, -0.0000000033),
    0.9: (3.1686376318, 0.5028278962, -0.0131863584, 0.0017195478, -0.0000849343, 0.0000112661, -0.0000008526, 0.0000001097, -0.0000000111),
    0.95: (3.6972295694, 0.5577576800, -0.0120569047, 0.0021656487, -0.0000928694, 0.0000167871, -0.0000011746, 0.0000001886, -0.0000000188),
    0.975: (4.1263833080, 0.6072087130, -0.0111775311, 0.0025222372, -0.0001030154, 0.0000215205, -0.0000015020, 0.0000002641, -0.0000000266),
    0.98: (4.2492308341, 0.6220979792, -0.0109402193, 0.0026194445, -0.0001067367, 0.0000228436, -0.0000016112, 0.0000002866, -0.0000000291),
    0.99: (4.5943687038, 0.6655529807, -0.0103177175, 0.0028769563, -0.0001188426, 0.0000264205, -0.0000019518, 0.0000003507, -0.0000000369),
}


def cutoff(H, alpha=.05):
    """critical value of T_n = n (xbar-mu0)^2 / (n^-2 sum S_k^2) for a test of size alpha in {.2, .1, .05, .025, .02, .01}"""
    if not .5 <= H <= 1 - 1e-6:
        raise ValueError("the formula is certified for 1/2 <= H <= 1-1e-6; use coscert.law.Bridge(H).quantile otherwise")
    a = COEF[round(1 - alpha, 3)]
    t = math.acos(max(-1., min(1., 4 * H - 3)))
    return math.exp(sum(c * math.cos(m * t) for m, c in enumerate(a))) / (1 - H)


def statistic(x, mu0=0.):
    x = np.asarray(x, float)
    n = len(x)
    return float(n ** 3 * (x.mean() - mu0) ** 2 / (np.cumsum(x - x.mean()) ** 2).sum())


def test_mean(x, mu0, H, alpha=.05):
    """two-sided test of mean mu0 with known memory H; the p-value is (lower end, upper end) of a certified enclosure"""
    from flint import arb
    from .law import Bridge
    T = statistic(x, mu0)
    p = Bridge(arb(repr(H))).sf(arb(T))
    c = cutoff(H, alpha)
    return dict(statistic=T, cutoff=c, reject=T > c, pvalue=(max(0., float(p.lower())), min(1., float(p.upper()))))


test_mean.__test__ = False


def mean_interval(x, Hbar=.95, q=None):
    """95% interval for the mean with unknown H in [1/2, Hbar], Hbar in {.9, .95, .99}; q cosine coefficients out of {12, 24, 48}"""
    from .interval import confidence_interval, load_interval
    n = len(x)
    if q is None:
        ok = [k for k in (12, 24, 48) if math.pi * k / n <= .4]
        if not ok:
            raise ValueError("the sample is too short: n >= 95 is needed")
        q = max(ok)
    return tuple(map(float, confidence_interval(x, load_interval(os.path.join(RES, "E5_interval_%d_%g.json" % (q, Hbar))))))
