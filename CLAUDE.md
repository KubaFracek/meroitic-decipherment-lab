# CLAUDE.md — Meroitic Decipherment Lab

## Overview

Computational epigraphy and historical-linguistics lab covering **428 Meroitic funerary and royal inscriptions** across `EXP00`–`EXP32` (Waves 1–5), with an interlinear reader and reproducible Python pipelines.

## Commands

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Run unit tests (31 tests)
python -m unittest discover -s tests -v

# Syntax check
python -m compileall -q src experiments

# Full reproducible pipeline (Waves 1–5)
python run_all.py
```

## Methodological Rules (Strict)

1. **Zero-leakage blind holdouts:** Never tune parameters, lexicons, or rules on held-out inscriptions defined in `data/processed/`.
2. **Controls & nulls:** Every new comparative or morphological claim must report permutation nulls and negative controls (e.g., unrelated language families).
3. **Separate observation from hypothesis:** Distinguish attested sign/morph patterns and established scholarly glosses from proposed statistical candidates.
4. **Reproducibility:** Keep `MANIFEST.sha256` accurate when tracked corpus or report files change, and commit deterministic `metrics.json` outputs.
