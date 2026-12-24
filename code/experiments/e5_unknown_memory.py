"""E5: the confidence interval for the mean with unknown memory H in [1/2, Hbar], from q low-frequency cosine coefficients.
usage: python e5_unknown_memory.py <q> <Hbar>
Writes the weights, the non-coverage and the expected length (in units of sd(xbar)) at every grid point, and the lower bound on
the average expected length of every scale-equivariant 95% confidence set based on the same coordinates."""
import json, math, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from scipy import stats
from scipy.special import gammaln
from coscert.interval import MeanInterval, limit_cov, memory_grid
NCAL, NEVAL, NLEN = 1000000, 400000, 40000                  # draws per grid point: calibration, miss rate, length
RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")


def main():
    t0, q, hbar = time.perf_counter(), int(sys.argv[1]), sys.argv[2]
    hs = memory_grid(float(hbar))
    T = MeanInterval([limit_cov(H, q) for H in hs], hs)
    T.fit(.05, 10000, 11)
    cut = T.calibrate(.05, NCAL, 14)
    nc, L, B, E, SL = T.evaluate(.05, NEVAL, NLEN, 12, cut)
    lam = T.weights()
    known = 2 * stats.t.ppf(.975, q) * math.sqrt(2 / q) * math.exp(gammaln((q + 1) / 2) - gammaln(q / 2)) * np.sqrt(T.om[:, 0])
    pw = {}
    for H in (.5, .7, .9):
        j = hs.index(H)
        Y = T.draws(j, 40000, np.random.default_rng([13, j]))
        p = T.parts(Y[:, 1:])
        pw[str(H)] = [float((T.excess(p, Y[:, 0] + d) > 0).mean()) for d in (0, 1, 2, 2.8, 4, 6, 10)]
    json.dump(dict(q=q, hbar=float(hbar), H=hs, lognull=T.ll.tolist(), weight=lam.tolist(), noncoverage=nc.tolist(), length=L.tolist(), bound_length=B.tolist(),
                   empty=E.tolist(), length_se=SL.tolist(), bound_shift=cut, draws=[NCAL, NEVAL, NLEN], known=known.tolist(), mean_length=float(L.mean()), bound=float(B.mean()), power=pw),
              open(os.path.join(RES, f"E5_interval_{q}_{hbar}.json"), "w"))
    print("q %d Hbar %s  worst non-coverage %.4f  mean length %.3f  bound %.3f  known H %.3f  empty %.4f" % (q, hbar, nc.max(), L.mean(), B.mean(), known.mean(), E.max()),
          {k: [round(100 * x, 1) for x in v] for k, v in pw.items()}, "%.0fs" % (time.perf_counter() - t0), flush=True)


main()
