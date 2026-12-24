"""Everything that depends on the interval for unknown memory: E5 (weights and bound), the interval part of E6, and E7.
usage: python run_unknown.py [workers]      (the test part of E6 must have been run before: e6_benchmark.py tests <kind> <n> <part> <parts>)"""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
W = int(sys.argv[1]) if len(sys.argv) > 1 else 5


def go(jobs):
    def one(a):
        p = subprocess.run([sys.executable, "-B"] + a, cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(" ".join(a), "exit", p.returncode, p.stdout[-400:].strip(), p.stderr[-1500:], flush=True)
        return p.returncode
    with ThreadPoolExecutor(W) as ex:
        if any(ex.map(one, jobs)):
            raise SystemExit("failed")


t = time.time()
e6 = "e6_benchmark.py"
go([["e5_unknown_memory.py", q, h] for q in ("48", "24", "12") for h in ("0.99", "0.95", "0.9")])
go([["e5_between_grid.py", str(W)]])
print("E5 done", time.time() - t, flush=True)
go([[e6, "intervals", k, n, str(i), str(W)] for n in ("500", "100") for k in ("grid", "run", "rob") for i in range(W)])
go([[e6, "adjust", n, str(i), str(W)] for n in ("500", "100") for i in range(W)])
go([[e6, "adjust", n, str(-1 - i), str(W)] for n in ("500", "100") for i in range(W)])
go([[e6, "merge"]])
go([["e7_empirical.py", s] for s in ("nile", "nbs")])
print("ALL DONE", time.time() - t, flush=True)
