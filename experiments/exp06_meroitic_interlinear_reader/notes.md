# EXP06 — Deterministic Meroitic Interlinear Reader & Readable Editions

- Implemented `src/meroitic_reader.py` with calibrated 4-tier confidence tagging (`Tier A`, `Tier B`, `Tier C`, `Tier D`) and `strict_blind` quarantine mode (0 Tier B leaks in `strict_blind`).
- Generated clean English + Meroitic Cursive Unicode (`U+109A0–U+109B7`) + scholarly transliteration editions in `experiments/exp06_meroitic_interlinear_reader/readable_editions/` for:
  - Karanog funerary benchmark (`REM 0217`)
  - Unseen blind cemetery epitaph (`Sh. 19`)
  - `REM 1003` (Akinidad Stela, opening 50 tokens)
  - `REM 1044` (Taneyidamani Stela, opening 50 tokens)
  - `REM 0094` (Kalabsha Inscription, opening 45 tokens)
- **Split-wide `strict_blind` token resolution:**
  - `explore_train`: Tier A = 43.9%, Tier C (morph parsed) = 37.9%, Tier D (unresolved) = 18.2%
  - `blind_test_funerary`: Tier A = 40.8%, Tier C = 35.6%, Tier D = 23.6%
  - `blind_test_royal`: Tier A = 31.4%, Tier C = 37.5%, Tier D = 31.1%
