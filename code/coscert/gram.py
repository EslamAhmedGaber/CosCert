"""Closed covariances of the fixed-smoothing statistics (Proposition 1) and constructors of their laws."""
from .law import arb, acb, arb_mat, PI, FiniteForm


class Gram:
    def __init__(s, H, K):
        H = arb(H)
        b = 2 * H - 1
        s.H, s.b = H, b
        s.P, s.R = [arb(1)], [arb(0)]
        for k in range(1, K + 1):
            f = acb(0, k * PI).hypgeom_1f1(b, b + 1)
            s.P.append(f.real)
            s.R.append(f.imag)

    def G(s, k, l):
        """E[int h_k dB_H int h_l dB_H], h_0 = 1, h_k = sqrt2 cos(k pi t)"""
        if k > l:
            k, l = l, k
        if (k + l) % 2:
            return arb(0)
        if l == 0:
            return arb(1)
        if k == 0:
            return -2 * arb(2).sqrt() * s.H * s.R[l] / (PI * l)
        if k == l:
            return 2 * s.H * (s.P[k] - (1 - s.b) * s.R[k] / (k * PI))
        return 4 * s.H / PI * (l * s.R[l] - k * s.R[k]) / (k * k - l * l)

    def S(s, i, j):
        """E[int sin(i pi t) dB_H int sin(j pi t) dB_H]"""
        if (i + j) % 2:
            return arb(0)
        if i == j:
            return s.H * (s.P[i] + (1 + s.b) * s.R[i] / (i * PI))
        return s.H / PI * ((s.R[i] + s.R[j]) / (i + j) - (s.R[i] - s.R[j]) / (i - j))


def ewc_law(H, B, G=None):
    """t^2 of the cosine-series statistic with B terms: Z^2 / (B^-1 sum_{k<=B} Lambda_k^2)"""
    G = G or Gram(H, B)
    A = arb_mat(B, B, [G.G(i, j) / B for i in range(1, B + 1) for j in range(1, B + 1)])
    return FiniteForm(A, [G.G(0, j) / arb(B).sqrt() for j in range(1, B + 1)])


def hi_law(H, m, G=None):
    """tau^2 of the fixed-m (Daniell) statistic: Z^2 / (m^-1 sum_{j<=m} (C_j^2 + S_j^2))"""
    G = G or Gram(H, 2 * m)
    n = 2 * m
    A = arb_mat(n, n)
    for i in range(1, m + 1):
        for j in range(1, m + 1):
            A[i - 1, j - 1] = G.G(2 * i, 2 * j) / 2 / m
            A[m + i - 1, m + j - 1] = G.S(2 * i, 2 * j) / m
    return FiniteForm(A, [G.G(0, 2 * j) / arb(2).sqrt() / arb(m).sqrt() for j in range(1, m + 1)] + [arb(0)] * m)
