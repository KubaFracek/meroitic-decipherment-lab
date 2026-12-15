# EXP18 — 4-Channel Joint Decipherment (EM Proto-NES × POS × Domain × PPMI-SVD)

## Part A — Blind 24-Concept Retrieval (1-Channel Phonology -> 4-Channel Joint, Within-POS Permutations)
| Family | 1-Ch Top-3 | **4-Ch Top-1** | **4-Ch Top-3** | **4-Ch MRR** | Within-POS `z` | BH `q` | Pass? |
|---|---:|---:|---:|---:|---:|---:|---|
| `pan_nubian_5branch` | 29.2% | **37.5%** | **75.0%** | **0.576** | **+2.77** | **0.0160** | `True` |
| `control_basque` | 20.8% | **16.7%** | **25.0%** | **0.319** | **+1.35** | **0.2058** | `False` |
| `control_finnish` | 25.0% | **20.8%** | **45.8%** | **0.370** | **+0.34** | **0.4995** | `False` |
| `control_swahili` | 12.5% | **16.7%** | **20.8%** | **0.283** | **-0.17** | **0.5594** | `False` |

## Part B — Domain+POS-Constrained Full-Corpus Unknown Frontier (`freq >= 4`)
- Unknown stems screened: **92**
- Global vs size-matched Basque: `{'mean_pan_nubian': 0.5694, 'mean_control': 0.6063, 'diff': -0.0369, 'perm_p': 0.986014}`
- Global vs size-matched Finnish: `{'mean_pan_nubian': 0.5694, 'mean_control': 0.6079, 'diff': -0.0385, 'perm_p': 0.994006}`
- Individual stems passing `max-of-k` BH-FDR (`q < 0.05`): **4**
