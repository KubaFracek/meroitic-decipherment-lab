# EXP00 — Meroitic Corpus Audit, Standardization & Frozen Splits

- **Clean unique inscriptions:** 397 (396 open CC BY 4.0 Griffith editions + `REM 1044` Taneyidamani FHN transliteration)
- **Clean tokens (excluding `□` barriers):** 7,068 across 2,959 unique word types (2,247 hapax legomena = 75.9%)
- **Explicit lacuna barriers (`□`):** 520 (strictly blocking cross-gap bigrams/collocations)
- **Synthetic augmentation rejected:** Otten `mero-corpus.txt` (18,090 lines, ~98% name-swapped synthetic duplication) excluded completely.
- **Layered known lexicon:** 82 scholarly headwords + 25 grammatical morphemes (Griffith / Rilly & de Voogt 2012 provenance).
- **Frozen splits (`seed=20261215`, SHA-256 `f6052563bb718401...`):**
  - `explore_train`: 312 inscriptions (3,974 clean tokens)
  - `blind_test_funerary`: 67 inscriptions from completely held-out cemeteries (1,323 clean tokens)
  - `blind_test_royal`: 18 royal/monumental inscriptions incl. `REM 1003`, `REM 1044`, `REM 0094` (1,771 clean tokens)
