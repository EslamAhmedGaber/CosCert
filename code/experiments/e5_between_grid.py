"""E5, second part: miss rate of the stored interval at the midpoints between the values of H for which it was built.
usage: python e5_between_grid.py [workers]      (reads results/E5_interval_*.json, writes results/E5_between_grid.json)"""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from coscert.interval import MeanInterval, limit_cov
RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
N, BATCH = 400000, 50000


def one(a):
    q, hbar = a
    d = json.load(open(os.path.join(RES, f"E5_interval_{q}_{hbar}.json")))
    T = MeanInterval([limit_cov(H, q) for H in d["H"]], d["H"], np.array(d["lognull"]))
    mid, nc = [round((x + y) / 2, 5) for x, y in zip(d["H"], d["H"][1:])], []
    for j, H in enumerate(mid):
        L, rng, k = np.linalg.cholesky(limit_cov(H, q)).T, np.random.default_rng([15, q, j]), 0
        for _ in range(N // BATCH):
            Y = rng.standard_normal((BATCH, q + 1)) @ L
            k += int((T.excess(T.parts(Y[:, 1:]), Y[:, 0]) > 0).sum())
        nc.append(k / N)
    print(q, hbar, "midpoints", len(mid), "largest miss rate", max(nc), "at", mid[int(np.argmax(nc))], " on the grid", max(d["noncoverage"]), flush=True)
    return f"{q}|{hbar}", dict(H=mid, noncoverage=nc)


if __name__ == "__main__":
    t = time.perf_counter()
    J = [(q, h) for q in (48, 24, 12) for h in ("0.99", "0.95", "0.9")]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as ex:
        out = dict(ex.map(one, J))
    json.dump(dict(draws=N, settings=out), open(os.path.join(RES, "E5_between_grid.json"), "w"))
    print("BETWEEN DONE", round(time.perf_counter() - t), "s", flush=True)
