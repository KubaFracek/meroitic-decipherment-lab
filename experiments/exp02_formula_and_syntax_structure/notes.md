# EXP02 — Funerary Formulaic Rigidity vs. Royal Stelae Prose Structure

- **Genre divergence (strictly gap-safe bigrams, zero cross-`□` pairing):**
  - Funerary (`explore_train`): TTR = **0.396**, entropy = **8.49 bits**, top-20 token concentration = **37.2%**
  - Funerary (`blind_test_funerary`): TTR = **0.494**, entropy = **8.19 bits**, top-20 concentration = **35.2%**
  - Royal monumental (`blind_test_royal`): TTR = **0.584**, entropy = **9.43 bits**, top-20 concentration = **17.3%**
  - Royal out-of-vocabulary type rate vs. funerary train: **89.8%** (confirming why funerary formulas fail to translate ~80% of royal stelae).
- **SOV clause-final verbal/copular asymmetry (1,000 permutations + BH-FDR):**
  - Funerary verbal/copular mean pos = **0.495** vs other = **0.529** (p = 0.9960, q = 0.9960)
  - Funerary verbal/copular vs invocation = **0.495** vs **0.161** (p = 0.0010, q = 0.0040)
  - Royal verbal/copular vs other = **0.525** vs **0.504** (p = 0.2208, q = 0.2944)
- **Royal stelae block decomposition (`REM 1003`, `REM 1044`, `REM 0094`):**
  - Proper names, toponyms/locatives (`-te`), verbal predicates (`-bhe/-kete/-lowi/-wi`), and determined nominals (`-l/-li/-se`) cleanly separated without hallucinating semantic glosses.
