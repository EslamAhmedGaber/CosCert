# CosCert

Code, data and stored results for the paper

**CosCert: Certified critical values and near-optimal intervals for the mean under long memory**
Eslam Ahmed, Mohamed A. El-Beltagy, Ahmed Etman and Sroor M. Elnady

## Use the method

```python
import sys; sys.path.insert(0, "code")
from coscert.api import cutoff, test_mean, mean_interval

cutoff(0.8)                       # 5% critical value of the self-normalised statistic at H = 0.8 (one line, no table)
test_mean(x, mu0=0.0, H=0.8)      # statistic, cutoff, certified enclosure of the limit p-value
mean_interval(x, Hbar=0.95)       # 95% interval for the mean when only 1/2 <= H <= 0.95 is known
```

`cutoff` keeps the limiting size within 3.4e-8 of nominal at every real H in [1/2, 1 - 1e-6]; this is proved (Theorem 8).
`mean_interval` is calibrated by simulation, for n of about 100 or more. Any Gaussian ratio (Z + delta)^2 / D can be evaluated with
`coscert.law.FiniteForm`, and the limit law at any 0 < H < 1 with `coscert.law.Bridge(H).sf(c)`; both return an interval that
contains the exact value.

## Install and test

Python 3.12 (3.10 or later should work): `pip install -r requirements.txt`. Then, from this folder,

```
python code/tests/test_coscert.py         14 tests, about 20 seconds (pytest works too)
python code/run_all.py --list             every command behind the paper
python code/run_all.py e1 e2              repeat selected experiments (writes to results/)
python paper/build_paper.py               all numbers and tables of the paper from results/, then both PDF editions
python paper/build_supp.py                the same for the supplement (run after build_paper.py)
```

The last two need pdfLaTeX. They stop with an error if a statement in the text no longer agrees with the stored results.
`python code/figures/make_figures.py <folder>` redraws the figures. The published layout (`figures_out/`) was made with a layout library of the authors that is
not distributed; without it the script draws the same data in plain matplotlib.

## Contents

| Path | Contents |
|---|---|
| `code/coscert/` | `law.py` contour formula with error bounds; `gram.py` fixed-smoothing statistics; `uniform.py` certificate for every real H; `interval.py` interval for unknown memory; `api.py` short interface |
| `code/experiments/` | E1-E9, mapped to the tables and figures in Section S.6 of the Supplementary Material |
| `code/p3/`, `code/experiments_v1/` | earlier independent implementation (spectral truncation, exact time-domain laws, simulation) and the scripts that wrote `data/archive_v1/` |
| `code/figures/` | figure script |
| `code/tests/` | unit and stress tests |
| `data/` | the two series, the ledgers of published critical values and rejection rates, and `archive_v1/` (stored results of the earlier implementation, used as independent checks) |
| `results/` | stored results of E1-E9 (JSON) |
| `paper/` | text templates, number generators and reference list |
| `SHA256SUMS.txt` | checksums of all files |

The per-sample output of the simulation study (about 0.6 GB) is not included; `python code/run_all.py e6tests e5e6e7` writes it to
`raw/` again from the stored seeds. Timings (E3, `clock`) depend on the machine and must be run on an idle one.

## What is certified and what is simulated

Critical values, sizes with known memory, power and the uniform error bound are enclosures in outward-rounded ball arithmetic
(python-flint). Everything with unknown memory (weights, coverage and length of the interval, its lower bound, plug-in methods) is
Monte Carlo output with the stated number of draws.
