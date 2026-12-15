# EXP22 — Rowan OCP Phonotactic Audit & 14-Language Genealogical Showdown

## Part A — Kirsty Rowan (2006) Consonantal OCP Co-Occurrence Law (Blind Replication)
- `explore_train`: Homorganic O/E = **0.653** (`obs=0.268` vs `exp=0.411`, per-place `{'LAB': 0.202, 'COR': 0.782, 'DOR': 0.249}`, `BH q = 0.0010`, significant=`True`)
- `blind_test_funerary`: Homorganic O/E = **0.609** (`obs=0.253` vs `exp=0.416`, per-place `{'LAB': 0.098, 'COR': 0.725, 'DOR': 0.273}`, `BH q = 0.0010`, significant=`True`)
- `blind_test_royal`: Homorganic O/E = **0.694** (`obs=0.295` vs `exp=0.425`, per-place `{'LAB': 0.243, 'COR': 0.816, 'DOR': 0.159}`, `BH q = 0.0010`, significant=`True`)
- **Native NES vs. Egyptian Loanword Phonotactic Classifier:** LOO ROC-AUC = **0.8396** (`p = 0.0010`); `/p/` appears in **40%** of Egyptian loanwords vs. **0%** of native NES roots!

## Part B — Historic 14-Language Showdown (Rilly NES vs. Rowan Afro-Asiatic vs. Controls)
| Rank | Language | Hypothesis Group | `n` | `z` | AUC | OT 1-to-1 Hits | Perm `p` | BH `q` | Pass? |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | NES: Dongolawi (CND) | Rilly NES | 24 | **+3.66** | 0.645 | 3/24 (12%) | 0.0010 | **0.0075** | `True` |
| 2 | NES: Proto-Nubian (CND) | Rilly NES | 22 | **+3.47** | 0.658 | 3/22 (14%) | 0.0010 | **0.0075** | `True` |
| 3 | NES: Kenzi (CND) | Rilly NES | 23 | **+2.79** | 0.677 | 4/23 (17%) | 0.0060 | **0.0300** | `True` |
| 4 | NES: Nobiin (CND) | Rilly NES | 24 | **+2.75** | 0.615 | 4/24 (17%) | 0.0080 | **0.0300** | `True` |
| 5 | NES: Midob (CND) | Rilly NES | 23 | **+1.82** | 0.565 | 1/23 (4%) | 0.0480 | **0.1439** | `False` |
| 6 | NES: Proto-Kordofan (CND) | Rilly NES | 22 | **+1.60** | 0.606 | 3/22 (14%) | 0.0639 | **0.1598** | `False` |
| 7 | Afro-Asiatic: Coptic (KELLIA) | Rowan Afro-Asiatic | 24 | **+1.19** | 0.555 | 2/24 (8%) | 0.1209 | **0.2491** | `False` |
| 8 | Control: Basque (UD-BDT) | Negative Control | 24 | **+1.13** | 0.550 | 3/24 (12%) | 0.1329 | **0.2491** | `False` |
| 9 | NES: Nyimang (ASJP) | Rilly NES | 19 | **+1.01** | 0.565 | 1/19 (5%) | 0.1578 | **0.2631** | `False` |
| 10 | NES: Old Nubian (CND) | Rilly NES | 24 | **+0.93** | 0.552 | 0/24 (0%) | 0.1798 | **0.2697** | `False` |
| 11 | Control: Finnish (UD-TDT) | Negative Control | 24 | **+0.76** | 0.538 | 0/24 (0%) | 0.2288 | **0.3120** | `False` |
| 12 | Afro-Asiatic: Cushitic (ASJP) | Rowan Afro-Asiatic | 19 | **+0.56** | 0.533 | 2/19 (11%) | 0.2897 | **0.3458** | `False` |
| 13 | NES: Nara (ASJP) | Rilly NES | 19 | **+0.52** | 0.543 | 2/19 (11%) | 0.2997 | **0.3458** | `False` |
| 14 | Control: Swahili (UD) | Negative Control | 24 | **+0.24** | 0.498 | 3/24 (12%) | 0.4006 | **0.4292** | `False` |
| 15 | Afro-Asiatic: Beja (ASJP) | Rowan Afro-Asiatic | 16 | **-1.43** | 0.405 | 0/16 (0%) | 0.9221 | **0.9221** | `False` |
