# EXP05 — Royal Stelae Frontier (`REM 1003`, `REM 1044`, `REM 0094`) & Scaling Laws

## Formal Epistemic Ceiling (Heaps' Law & Zipf's Law)
- **Full clean corpus (surface tokens, N=7,068):** Heaps `beta = 0.814` (`R^2 = 1.000`), Zipf `alpha = 0.642`, **hapax ratio = 75.9%**, recurring (`freq >= 3`) types = **12.8%** (covering **58.8%** of tokens).
- **Full clean corpus after `exp01` morphological stem stripping:** unique types drop from 2,959 → **1,256** (Heaps `beta` drops 0.814 → **0.634**, hapax drops 75.9% → **60.4%**).
- **3 Long Royal Stelae (`REM 1003`, `REM 1044`, `REM 0094`, N=1,288):** Surface Heaps `beta = 0.844`, **hapax = 72.1%** (after stem stripping: `beta = 0.668`, hapax = **52.7%**).

## Token-Level Resolution Ceiling on the 3 Royal Stelae
| Stela | Clean Tokens | Confirmed Lexicon | Morphologically Parsed (Unknown Root) | Bare Unresolved |
|---|---:|---:|---:|---:|
| `REM 1003` (Akinidad) | 340 | 27.9% | 63.2% | 8.8% |
| `REM 1044` (Taneyidamani) | 722 | 27.3% | 42.8% | 29.9% |
| `REM 0094` (Kalabsha) | 226 | 19.9% | 69.0% | 11.1% |

## Top 30 Recurring Untranslated Royal Stems — Grammatical Profile Distribution
{
  "verbal_predicate_candidate": 4,
  "bare_nominal_or_verbal_root_unresolved": 12,
  "royal_epithet_or_anthroponym_slot": 3,
  "title_or_epithet_nominal": 1,
  "toponym_or_locative_candidate": 6,
  "short_particle_or_root_unresolved": 2,
  "nominal_object_or_modifier": 2
}

All 30 stems retain explicit `[?]` semantic markers where neither confirmed lexicon nor BH-FDR-validated cross-lingual anchors establish a secure gloss.
