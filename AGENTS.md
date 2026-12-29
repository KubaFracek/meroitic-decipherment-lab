# Meroitic

Read `README.md` for the experiment waves (`EXP00`–`EXP32`) and `REPORT_WAVE5_EXP27_32.md` for the current synthesis. Start corpus checks with `experiments/exp00_corpus_audit_and_splits/notes.md`.

- Preserve source material and frozen blind-holdout splits in `data/processed/`. Keep held-out inscriptions out of model development and report any prior exposure.
- Inspect the target script before running it. Use a separate working copy for experiments that regenerate tracked results. Record the input version, seed, baseline, and metric for new analyses.
- Separate externally corroborated readings from tentative statistical hypotheses. Cite the experiment path and describe limitations.
- Run `git diff --check`, `python -m compileall -q src experiments`, and `python -m unittest discover -s tests -v`. State which checks ran.
