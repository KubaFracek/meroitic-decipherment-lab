# EXP10 — Full Prefix, Compound & Confirmed-Allograph Decomposition

## Coverage Gains (Wave 1 Suffix-Only -> Wave 2 Prefix + Compound + Allograph)
- `blind_test_royal`: **30.2% → 36.6%** (**+6.4 pp**)
- `REM 1003` (Akinidad): **35.9% → 42.1%** (**+6.2 pp**)
- `REM 1044` (Taneyidamani): **30.9% → 39.5%** (**+8.6 pp**)
- `REM 0094` (Kalabsha): **19.0% → 24.8%** (**+5.8 pp**)

## Anti-Overfitting Negative Control Audit (Exact Same Parser on Unrelated Languages)
- Meroitic `blind_test_royal` unique-type anchor rate: **21.5%**
- Basque false-positive rate: **1.60%** (13.45x enrichment, `BH q = 0.0010`)
- Finnish false-positive rate: **0.40%** (53.78x enrichment, `BH q = 0.0010`)
- Swahili false-positive rate: **0.00%** (215135.14x enrichment, `BH q = 0.0010`)
