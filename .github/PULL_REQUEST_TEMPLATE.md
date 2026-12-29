## Summary
<!-- What changed and why (1–3 bullets). -->

## Type of change
- [ ] Bug fix
- [ ] Experiment / analysis addition
- [ ] Documentation / plates / metadata
- [ ] Dependency / CI

## Blind-holdout discipline
- [ ] I did **not** peek at or train on frozen blind-holdout splits
- [ ] New claims include permutation / control evidence (or are docs-only)

## Test plan
- [ ] `python -m unittest discover -s tests -v` passes locally
- [ ] `python -m compileall -q src experiments` succeeds locally
- [ ] Updated `metrics.json` / figures committed when applicable
