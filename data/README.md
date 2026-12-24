# Data

- `nile_minima_622_1284.csv`: annual minimum water level of the Nile at the Roda gauge, AD 622-1284, in centimetres (Toussoun 1925); 663 values, no
  gaps. Distributed as `NileMin` in the R package longmemo (https://cran.r-project.org/package=longmemo).
- `series/NBSdiff1kg.R`, `.Rd`: 289 weighings of the NBS 1 kg check standard, deviations from 1 kg in micrograms, unchanged from the R package
  longmemo (licence GPL-2 or later), with its documentation page.
- `ledger_critical_values.csv`: 245 published critical values with source, table, page, normalisation and tail. The paper audits 233 of them; the other 12
  are eight values for a different statistic and four mirrored lower-tail points of values already counted (Section S.4).
- `ledger_rejection_rates.csv`: published simulated rejection rates used as external checks.
- `archive_v1/`: results of the earlier implementation: exact finite-sample sizes (`E3_rates_*`), plug-in simulations (`E3b_*`, `E3d_*`), audit inputs
  (`E4_*`), rescaled cutoffs (`E6b_*`) and fixed-smoothing power (`E7_*`). They are inputs of figures 4 and 6 and independent checks elsewhere.
