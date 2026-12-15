# EXP04 — Blind Test of the Northern East Sudanic (Old Nubian / NES) Hypothesis vs. Basque & Finnish Controls

## Test 1 — Semantic-Matched Core Vocabulary (Confirmed Non-Egyptian Meroitic Core, 1,000 Permutations + BH-FDR)
| Target Language / Family | Concepts | Obs Sim | Perm Null | Delta | z-score | Perm p | BH q | Pass (q<0.05) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Old Nubian (`onw`, CND Apache 2.0)** | 24 | 0.1896 | 0.1935 | -0.0039 | -0.32 | 0.6064 | 0.6064 | False |
| **Proto/Nile Nubian (`pnu+fia+dgl`, CND)** | 24 | 0.2345 | 0.2039 | +0.0306 | +2.61 | 0.0050 | 0.0250 | True |
| **Wider NES (`Nara/Taman/Nyimang`, ASJP)** | 19 | 0.2072 | 0.1903 | +0.0168 | +0.92 | 0.1848 | 0.4620 | False |
| **Negative Control: Basque (UD-BDT)** | 24 | 0.2055 | 0.1969 | +0.0086 | +0.30 | 0.3636 | 0.4895 | False |
| **Negative Control: Finnish (UD-TDT)** | 24 | 0.2076 | 0.2012 | +0.0064 | +0.24 | 0.3916 | 0.4895 | False |

## Test 2 — Grammatical Suffix Alignment (7 Core Agglutinative Suffixes)
- Old Nubian: delta = +0.2049, p = 0.0160, BH q = 0.0480
- Basque (control): delta = -0.0289, p = 0.6893, BH q = 0.6893
- Finnish (control): delta = +0.0443, p = 0.2428, BH q = 0.3641

## Test 3 — Blind Scan of Unknown Royal Stelae Stems (`blind_test_royal`, freq >= 3, size/length-matched lexicons N=422)
- Unknown royal stems tested: **81**
- Global Old Nubian vs Basque: diff = -0.0094 (p = 0.7862, q = 0.8561)
- Global Old Nubian vs Finnish: diff = -0.0144 (p = 0.8561, q = 0.8561)
- **Global negative-control gate passed (Old Nubian beats BOTH Basque & Finnish):** **False**
- **Validated blind unknown-stem cognates (passing BOTH global gate AND BH-FDR):** **0** (raw 3-letter phonetic lookalikes before global gate: 16)
- Verdict: GLOBAL NULL RESULT (0 validated blind cognates): Across 81 recurring unknown royal stems, Old Nubian mean best similarity (0.7268) does NOT exceed length-matched Basque (0.7361, q=0.856) or Finnish (0.7412, q=0.856). Raw phonetic collisions (mainly 3-letter CVC lookalikes) are therefore rejected by the global negative-control gate: phonetic matching without semantic anchors cannot break the ~80% royal stelae wall.
