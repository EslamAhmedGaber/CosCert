"""Every computation of the paper, in order.   python code/run_all.py --list      print the commands
                                             python code/run_all.py e1 e4        run these experiments
                                             python code/run_all.py all          run everything (about one hour on six cores)
Results are written to results/. Times in E3 'clock' are wall-clock times: run it alone on an idle machine."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
W = 5
par = lambda s, *a: [[s, *a, str(i), str(W)] for i in range(W)]
E1, E2, E3, E4, E6, E8, E9 = ("e1_surface_certificate.py", "e2_tables.py", "e3_checks.py", "e4_power_audit.py", "e6_benchmark.py", "e8_finite_check.py", "e9_figure_data.py")
P3, OLD = HERE, os.path.join(os.path.dirname(HERE), "data", "archive_v1")
# name: list of stages; the commands of one stage may run at the same time
STAGES = {
    "e1": [par(E1, "cover"), par(E1, "disc"), par(E1, "nodes"), [[E1, "merge"]]],
    "e2": [par(E2, "sn"), par(E2, "fixed"), [[E2, "merge"]]],
    "e3": [[[E3, "half", P3]], [[E3, "finite", H] for H in ("0.05", "0.10", "0.20", "0.35", "0.50", "0.65", "0.80", "0.90")], [[E3, "clock", P3]]],
    "e4": [[[E4, "power", H] for H in ("0.10", "0.30", "0.50", "0.60", "0.70", "0.75", "0.80", "0.90", "0.99")], [[E4, "sn"], [E4, "hi"]]],
    "e6tests": [par(E6, "tests", k, n) for n in ("100", "500") for k in ("run", "grid", "rob")],
    "e5e6e7": [[["run_unknown.py", str(W)]]],
    "e8": [[[E8, OLD, "500"]]],
    "e9": [par(E9, "size"), [[E9, "merge"]], [[E9, "surface"], [E9, "eig"], [E9, "contour"]]],
}


def one(a):
    print("python", " ".join(os.path.relpath(x, os.path.dirname(HERE)) if os.path.isabs(x) else x for x in a), flush=True)
    return subprocess.run([sys.executable, *a], cwd=os.path.join(HERE, "experiments")).returncode


def main():
    names = sys.argv[1:] or ["--list"]
    if names == ["--list"]:
        for k, st in STAGES.items():
            print("\n" + k)
            for s in st:
                for a in s:
                    print("  python code/experiments/" + " ".join(os.path.relpath(x, os.path.dirname(HERE)).replace("\\", "/") if os.path.isabs(x) else x for x in a))
        return
    for k in STAGES if names == ["all"] else names:
        for s in STAGES[k]:
            with ThreadPoolExecutor(W) as ex:
                if any(ex.map(one, s)):
                    raise SystemExit("failed: " + k)


main()
