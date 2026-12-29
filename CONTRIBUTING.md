# Contributing

Thank you for your interest in this computational epigraphy laboratory.

## Ground Rules

1. **No speculative decipherment PRs.** Claims must be backed by a frozen blind
   holdout, permutation nulls, and calibrated positive/negative controls.
2. **Deterministic seeds.** Preserve the frozen splits in
   `data/processed/` and do not unseal blind holdouts in exploratory work.
3. **Reproducibility.** Every experiment folder should emit `metrics.json`,
   `notes.md`, and (where relevant) figures.

## Development Setup

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_all.py
```

## Pull Requests

1. Fork and create a feature branch from `main`.
2. Keep changes scoped (one experiment / one fix).
3. Run `python -m unittest discover -s tests -v` and `python -m compileall -q src experiments`.
4. Update the relevant report only when methodology or verified findings change.
5. Open a PR using the pull-request template and link related issues.

## Reporting Issues

Use the issue templates. For security-sensitive corpus or credential issues,
follow [`SECURITY.md`](SECURITY.md).

## Code of Conduct

Participation is governed by [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
