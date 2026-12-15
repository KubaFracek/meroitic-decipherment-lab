# EXP03 — Egyptian & Demotic Loanword Phonological Calibration

- **Confirmed calibration set:** 20 accepted Late Egyptian / Demotic → Meroitic loanwords (Griffith 1911; Rilly & de Voogt 2012).
- **Leave-One-Out (LOO) Validation:**
  - LOO ROC-AUC = **0.9727**, LOO MRR = **0.8700**
  - Top-1 Recall = **80.0%**, Top-3 Recall = **90.0%**
  - True pair similarity = **0.7627** vs permutation null = **0.2542** (**p = 0.0010**)
- **Extreme-Value Blind Screening (TLA Demotic / KELLIA Coptic vs. 1,000 max-of-500 Basque+Finnish null searches + BH-FDR):**
  - Unconfirmed recurring candidates screened (`n_texts >= 2`, `len >= 4`): **71**
  - Surviving strict BH-FDR (`q < 0.05`): **14**
