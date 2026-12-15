# Meroitic Computational Decipherment Laboratory — Final Technical Report (`EXP00`–`EXP07`)

**Repository:** `meroitic-decipherment-lab` (`d:\Dev\BYBLOS\Meroitic`)  
**Target Script & Language:** Meroitic (Kingdom of Kush, ~300 BCE – 400 CE; Unicode `U+10980–U+109FF`)  
**Random Seed (Frozen Splits & Permutations):** `20261215`  
**Methodology:** Zero synthetic augmentation, site- and genre-disjoint frozen blind holdouts, explicit epigraphic lacuna barriers (`□`), 1,000-iteration Monte Carlo permutation tests, size/length-matched unrelated agglutinative negative controls (Basque UD-BDT & Finnish UD-TDT), and Benjamini-Hochberg FDR (`q < 0.05`).

---

## Executive Summary

Unlike genuinely undeciphered scripts (Linear A, Proto-Elamite, Rongorongo), Meroitic's 23-sign phonetic script was deciphered by F. Ll. Griffith in 1909–1911. The modern **Meroitic decipherment problem is linguistic, not paleographic**: while ~80–100 core lexemes, titles, deities, and grammatical affixes are known (mostly from formulaic funerary epitaphs and Egyptian/Demotic loanwords), **~70–80% of the long royal historical stelae** (`REM 1003` Akinidad, `REM 1044` Taneyidamani, `REM 0094` Kharamadoye) remain untranslated.

Across eight reproducible experiments (`EXP00`–`EXP07`), this laboratory establishes four quantitative findings:

1. **Zero-Leakage Corpus & Anti-Augmentation Audit (`EXP00`):** Existing machine-learning Meroitic datasets (`Joshua-Otten/Meroitic-Corpus` `mero-corpus.txt`, 18,090 lines) are **~98% synthetically augmented** via name-swapping (~27× inflation). Rejecting all synthetic duplication yields **397 unique genuine epigraphic inscriptions** (`7,068` clean tokens, `2,959` unique types, `520` explicit `□` lacuna barriers), partitioned into frozen, strictly disjoint `explore_train` (312 texts), `blind_test_funerary` (67 texts from unseen cemeteries Faras & Shablul), and `blind_test_royal` (18 royal/monumental texts including `REM 1003`, `REM 1044`, `REM 0094`).
2. **Unsupervised Morphology Generalizes Blindly Across Genres (`EXP01`, `EXP02`, `EXP05`):** Branching-entropy + suffix-stem PPMI fitted *strictly* on `explore_train` recovers the core Meroitic agglutinative suffix system (`-li, -l, -leb, -lo, -se, -to, -te, -lowi, -bḫte`) and separates stem/suffix boundaries blindly at **ROC-AUC = 0.9331** on unseen funerary cemeteries and **ROC-AUC = 0.9023** on held-out royal stelae (**BH `q = 0.0010`** for both), despite an **89.85% royal out-of-vocabulary type rate**. Stripping learned suffixes compresses Heaps' vocabulary growth exponent from `β = 0.814 → 0.634` corpus-wide (`0.844 → 0.668` on the 3 royal stelae) and cuts royal hapax legomena from `72.1% → 52.7%`.
3. **Northern East Sudanic (NES) Genetic Affiliation Confirmed on Anchored Core Items, Rejected on Unanchored Phonetic Fishing (`EXP04`):** Against unrelated agglutinative controls (Basque UD-BDT & Finnish UD-TDT), **Proto/Nile Nubian** beats chance on 24 semantic-matched non-Egyptian core lexemes (**`z = +2.61, p = 0.0050, BH q = 0.0250`**) and **Old Nubian** beats chance on 7 function-matched grammatical suffixes (**`Δ = +0.205, p = 0.0160, BH q = 0.0480`**), while Basque (`q = 0.490 / 0.689`) and Finnish (`q = 0.490 / 0.364`) sit strictly at null. **Critically**, however, an **unanchored blind phonetic scan** of 81 recurring unknown royal stems against size/length-matched lexicons (`N = 422`) yields a **global null**: Old Nubian (`0.7268`) does *not* beat Basque (`0.7361`, `q = 0.856`) or Finnish (`0.7412`, `q = 0.856`), yielding **`0` validated unanchored blind translations**.
4. **Calibrated Egyptian/Demotic Loanwords & Epistemic Frontier (`EXP03`, `EXP06`, `EXP07`):** Quantitative phonological calibration on 20 accepted Egyptian/Demotic loanwords achieves **LOO ROC-AUC = 0.9727** (`Top-1 = 80%`, `Top-3 = 90%`, `p = 0.0010`). Extreme-value blind screening against `max-of-500` Basque+Finnish null searches retains **14 of 71** recurring unconfirmed candidates (`BH q = 0.0051`, e.g. `mlomrse ← mr-mšꜥ`, `temey ← tmy`, `mlekye ← mr-kꜣ.t`, `tmne ← Tꜣ-mn`) as Tier B phonological hypotheses (strictly quarantined in `strict_blind`). In `strict_blind` mode, `src/meroitic_reader.py` resolves **40.8% Tier A + 35.6% Tier C** on unseen funerary epitaphs and **31.5% Tier A + 37.5% Tier C** on held-out royal texts—exposing a clean, unvarnished **~68–79% semantic unknown wall** on `REM 1003`, `REM 1044`, and `REM 0094`.

---

## 1. Visual Overview

![Plate 1: Meroitic Script Primer & Unsupervised Morphological Anatomy](assets/plate1_meroitic_script_primer_and_morphology.png)

![Plate 2: Blind NES / Old Nubian Validation, Negative Controls & Royal Stelae Frontier](assets/plate2_blind_nes_validation_and_royal_frontier.png)

---

## 2. Experiment-by-Experiment Audit & Results

### EXP00 — Clean Corpus Audit, Standardization & Frozen Splits
*Script:* [`experiments/exp00_corpus_audit_and_splits/run.py`](experiments/exp00_corpus_audit_and_splits/run.py) | *Metrics:* [`metrics.json`](experiments/exp00_corpus_audit_and_splits/metrics.json)

- **Anti-Augmentation Audit:** `Joshua-Otten/Meroitic-Corpus` (`Data/mero-corpus.txt`: 18,090 lines, 756,028 tokens) was audited and rejected due to ~98% synthetic name-swapping duplication (e.g., `wESi SEre yi qe` repeated 4,231×).
- **Clean Canonical Corpus (`data/processed/meroitic_corpus.json`):**
  - **397 unique inscriptions**: 396 open-licensed (`CC BY 4.0`) transcriptions of public-domain Griffith (1911–1925) editions (`MikeKovetsky/meroitic`) + `REM 1044` (Stela of King Taneyidamani, Gebel Barkal, unaugmented FHN/Hintze transliteration).
  - **7,068 clean tokens** across **2,959 unique surface types** (**2,247 hapax legomena = 75.94%**).
  - **520 explicit `□` lacuna barriers**; `src/meroitic_script.py` enforces zero cross-barrier bigrams or context windows.
  - **Canonical Hintze/Rilly transliteration** mapped 1-to-1 to Unicode **Meroitic Cursive (`U+109A0–U+109B7`)** and **Meroitic Hieroglyphs (`U+10980–U+1099D`)**.
- **Layered Known Lexicon (`data/processed/meroitic_known_lexicon.json`):** 82 scholarly headwords (47 `certain`, 34 `probable`, 1 `debated`) + 26 grammatical morphemes with per-entry provenance (Griffith 1911; Rilly 2004, 2010, 2016; Rilly & de Voogt 2012), stratified into `confirmed_meroitic_core`, `egyptian_demotic_loanword`, `egyptian_loanword_proper`, and `proper_name_or_place`.
- **Frozen Zero-Leakage Splits (`data/processed/splits.json`, `seed=20261215`):**

| Split | Inscriptions | Clean Tokens | Lacunae (`□`) | Scope / Disjointness Guarantee |
|---|---:|---:|---:|---|
| `explore_train` | 312 | 3,974 | 247 | Karanog funerary, Meroe cemeteries, ostraca, graffiti, short temple labels |
| `blind_test_funerary` | 67 | 1,323 | 180 | **100% site-disjoint funerary cemeteries** (Faras, Shablul, Dangel, Amara, Dakka) |
| `blind_test_royal` | 18 | 1,771 | 93 | All royal stelae (`REM 1003` 340w, `REM 1044` 722w, `REM 0094` 226w) + royal/temple texts ≥15w |

---

### EXP01 — Unsupervised Agglutinative Morphology & Suffix Segmentation
*Script:* [`experiments/exp01_morphology_and_suffix_segmentation/run.py`](experiments/exp01_morphology_and_suffix_segmentation/run.py) | *Metrics:* [`metrics.json`](experiments/exp01_morphology_and_suffix_segmentation/metrics.json)

Trained **strictly on `explore_train`** (zero exposure to `blind_test_funerary` or `blind_test_royal`), combining Left/Right Branching Entropy, paradigm breadth (`n_unique_stems`), standalone stem attestation, and stem–suffix PPMI:

- **Top 12 unsupervised suffixes induced from `explore_train`:** `-li` (0.759, Gold), `-ye` (0.741), `-l` (0.732, Gold), `-leb` (0.720, Gold), `-lo` (0.700, Gold), `-se` (0.698, Gold), `-to` (0.698, Gold), `-bxte` (0.694, verbal plural-dative chain `-bḫ-te`), `-k` (0.692, Gold), `-te` (0.673, Gold), `-r` (0.670), `-lowi` (0.662, Gold).
- **Blind Out-of-Sample Evaluation (1,000 Monte Carlo permutations + BH-FDR):**

| Blind Holdout Split | Task | Sample Size | ROC-AUC | Null Mean | Perm `p` | BH `q` |
|---|---|---:|---:|---:|---:|---:|
| `blind_test_funerary` (Faras/Shablul) | Internal `stem\|suffix` boundary | 267 boundaries (55 words) | **0.9331** | 0.5002 | 0.0010 | **0.0010** |
| `blind_test_funerary` (Faras/Shablul) | Grammatical suffix vs non-suffix ending | 115 recurring endings | **0.8873** | 0.5008 | 0.0010 | **0.0010** |
| `blind_test_royal` (`REM 1003/1044/0094`+) | Internal `stem\|suffix` boundary | 315 boundaries (86 words) | **0.9023** | 0.5012 | 0.0010 | **0.0010** |
| `blind_test_royal` (`REM 1003/1044/0094`+) | Grammatical suffix vs non-suffix ending | 179 recurring endings | **0.8168** | 0.5007 | 0.0010 | **0.0010** |

---

### EXP02 — Formulaic Funerary Syntax vs. Royal Stelae Narrative Structure
*Script:* [`experiments/exp02_formula_and_syntax_structure/run.py`](experiments/exp02_formula_and_syntax_structure/run.py) | *Metrics:* [`metrics.json`](experiments/exp02_formula_and_syntax_structure/metrics.json)

- **Genre Vocabulary Discontinuity:** Held-out royal stelae exhibit **89.85% out-of-vocabulary word types** relative to `explore_train` funerary texts (type Jaccard = `0.0495`), vs. `72.43%` for unseen funerary cemeteries (type Jaccard = `0.1080`). This quantitatively explains why funerary epitaph mastery does not transfer lexically to royal prose.
- **SOV Positional Asymmetry (1,000 permutations + BH-FDR, strictly inside undamaged segments):**
  - Funerary verbal/copular predicates (`mean rel pos = 0.495`) trail divine invocations (`0.161`) by **`+0.334`** (`p = 0.0010`, **`BH q = 0.0040`**).
  - Royal verbal/copular predicates (`0.525`) trail royal titles (`0.391`) by **`+0.134`** (`p = 0.0030`, **`BH q = 0.0060`**).
  - Inside long multi-clause unbroken segments, verbal endings do not sit exclusively at the stone's final token (`0.525` vs `0.504`, `q = 0.294`) because Meroitic royal narratives chain multiple short SOV clauses sequentially without clause-level punctuation.

---

### EXP03 — Egyptian & Demotic Loanword Phonological Calibration
*Script:* [`experiments/exp03_egyptian_loanword_calibration/run.py`](experiments/exp03_egyptian_loanword_calibration/run.py) | *Metrics:* [`metrics.json`](experiments/exp03_egyptian_loanword_calibration/metrics.json)

- **Leave-One-Out (LOO) Calibration on 20 Accepted Loanwords (`pesto`, `pelmos`, `perite`, `apote`, `ant`, `kroro`, `ssor`, `teter`, `at`, `tewiseti`, `wos`, `asori`, `amni`, `mnp`, `ms`, `pilqe`, `npte`, `pdeme`, `hbhne`, `soreyi`):**
  - **LOO ROC-AUC = 0.9727**, **LOO MRR = 0.8700**, **Top-1 Recall = 80.0%**, **Top-3 Recall = 90.0%**.
  - Mean true similarity = **`0.7627`** vs. 1,000-permutation null = **`0.2542`** (**`p = 0.0010`**).
- **Hardened Extreme-Value Blind Screening (`TLA Demotic v18` / `KELLIA Coptic`, CC BY-SA 4.0):**
  - To eliminate pre-selection cherry-picking bias, each of **71** recurring unconfirmed candidates (`n_texts ≥ 2`, `len ≥ 4`) was tested against **1,000 `max-of-500` searches** drawn from 4,000 unrelated Basque+Finnish lemmas + BH-FDR (`q < 0.05`).
  - **14 of 71 candidates survive BH-FDR (`q = 0.0051`)** as **Tier B phonological loanword hypotheses** (not proven translations), led by:
    - `mlomrse` (`title`, 16 texts) ← Demotic `mr-mšꜥ` ("general / overseer of the army", cf. confirmed `pelmos` = `pꜣ-mr-mšꜥ`; `sim = 0.764` vs `null_max500 = 0.549`)
    - `temey` (`noun`, 12 texts) ← Demotic `tmy` ("town/settlement"; `sim = 0.880` vs `0.693`)
    - `tmot` (`verb`, 6 texts) ← Demotic `tmṱ` (`sim = 0.925` vs `0.686`)
    - `tmne` (`place name`, 5 texts) ← Demotic `Tꜣ-mn` (`sim = 0.850` vs `0.639`)
    - `mlekye` (`title`, 2 texts) ← Egyptian `mr-kꜣ.t` ("overseer of works"; `sim = 0.736` vs `0.673`)
    - `dkretri` (`title`, 6 texts) ← Demotic `qrṱr` (`sim = 0.731` vs `0.654`)

---

### EXP04 — Blind Test of the Northern East Sudanic (Old Nubian / NES) Hypothesis vs. Basque & Finnish Controls
*Script:* [`experiments/exp04_nes_old_nubian_blind_test/run.py`](experiments/exp04_nes_old_nubian_blind_test/run.py) | *Metrics:* [`metrics.json`](experiments/exp04_nes_old_nubian_blind_test/metrics.json)

Independent comparative datasets (zero Meroitic rows inside CND or ASJP): **Comparative Nubian Dictionary** (`4nubianstudies/cnd-data`, Apache 2.0: 482 Old Nubian, 218 Proto-Nubian, 435 Nobiin, 407 Dongolawi), **Lexibank ASJP** (`CC BY 4.0`: 897 forms across Nara, Taman, Nyimang, Nubian), and two unrelated agglutinative controls (**Basque UD-BDT** & **Finnish UD-TDT**).

#### Test 1 & Test 2 — Anchored Genetic Affiliation (1,000 Permutations + BH-FDR)

| Test & Target Language Family | Items | Obs Sim | Perm Null | Excess `Δ` | `z` | Perm `p` | BH `q` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **T1: Proto/Nile Nubian (`CND`)** | 24 | 0.2345 | 0.2039 | **+0.0306** | **+2.61** | 0.0050 | **0.0250** | **PASS (q < 0.05)** |
| T1: Wider NES (`Nara/Taman/Nyimang`, ASJP) | 19 | 0.2072 | 0.1903 | +0.0168 | +0.92 | 0.1848 | 0.4620 | Null (underpowered) |
| T1: Old Nubian alone (`onw`, CND) | 24 | 0.1896 | 0.1935 | −0.0039 | −0.32 | 0.6064 | 0.6064 | Null (lexical drift) |
| T1: **Negative Control — Basque (UD-BDT)** | 24 | 0.2055 | 0.1969 | +0.0086 | +0.30 | 0.3636 | 0.4895 | **NULL** |
| T1: **Negative Control — Finnish (UD-TDT)** | 24 | 0.2076 | 0.2012 | +0.0064 | +0.24 | 0.3916 | 0.4895 | **NULL** |
| **T2: Old Nubian Core Suffixes** | 7 | 0.4067 | 0.2018 | **+0.2049** | — | 0.0160 | **0.0480** | **PASS (q < 0.05)** |
| T2: **Negative Control — Basque Suffixes** | 7 | 0.2031 | 0.2320 | −0.0289 | — | 0.6893 | 0.6893 | **NULL** |
| T2: **Negative Control — Finnish Suffixes** | 7 | 0.2365 | 0.1922 | +0.0443 | — | 0.2428 | 0.3641 | **NULL** |

#### Test 3 — Unanchored Blind Scan of 81 Recurring Unknown Royal Stelae Stems (The Hard Wall)
- Matched lexicon size per language: `N = 422` stems (exact phoneme-length-distribution matched).
- Mean best phonetic similarity across all 81 unknown royal stems (`freq ≥ 3`):
  - **Old Nubian (`onw`):** `0.7268`
  - **Basque control (`eu_bdt`):** `0.7361` (`Old Nubian − Basque = −0.0094`, `p = 0.786`, **`BH q = 0.856`**)
  - **Finnish control (`fi_tdt`):** `0.7412` (`Old Nubian − Finnish = −0.0144`, `p = 0.856`, **`BH q = 0.856`**)
- **Global Negative-Control Gate:** **FAILED** → **`0` validated unanchored blind cognates** admitted. Although 16 short 3-letter stems produce surface phonetic lookalikes (`sor`, `ado`, `dol`, `kek`), unrelated Basque and Finnish lexicons generate *at least as many* accidental CVC collisions. **Phonetic lookup without semantic/bilingual anchoring cannot translate unknown Meroitic royal vocabulary.**

---

### EXP05 — Royal Stelae Frontier (`REM 1003`, `REM 1044`, `REM 0094`) & Scaling Laws
*Script:* [`experiments/exp05_royal_stelae_frontier/run.py`](experiments/exp05_royal_stelae_frontier/run.py) | *Metrics:* [`metrics.json`](experiments/exp05_royal_stelae_frontier/metrics.json)

- **Heaps' Law (`V(N) = K · N^β`) & Zipf's Law (`f(r) ~ r^-α`):**

| Subcorpus & Representation | Tokens `N` | Types `V` | Heaps `β` | Zipf `α` | Hapax Ratio | Recurring (`≥3`) Token Share |
|---|---:|---:|---:|---:|---:|---:|
| Full Clean Corpus (Surface) | 7,068 | 2,959 | `0.8141` | `0.790` | **75.94%** | 56.1% |
| Full Clean Corpus (`EXP01` Stripped Stems) | 7,068 | 1,297 | **`0.6339`** | `0.937` | **60.43%** | 76.2% |
| 3 Royal Stelae (Surface) | 1,288 | 749 | `0.8435` | `0.630` | **72.09%** | 39.2% |
| 3 Royal Stelae (`EXP01` Stripped Stems) | 1,288 | 412 | **`0.6684`** | `0.796` | **52.67%** | 66.1% |

- **Top 30 Recurring Untranslated Royal Stems:** Grammatical roles (verbal predicate candidates like `seb` [25×], `qebe` [4×]; royal/title epithet slots like `wse` [9× across all 3 stelae], `eqe` [7×], `nete` [5×]; locative/toponym candidates like `tep` [5×], `tene` [3×]; administrative root `ḫrp` [11×]) were profiled strictly from suffix paradigms and gap-safe context, retaining `[?]` for every unproven lexical gloss.

---

### EXP06 & EXP07 — Deterministic Interlinear Reader, Unit Tests & Publication Plates
*CLI:* [`src/meroitic_reader.py`](src/meroitic_reader.py) | *Editions:* [`experiments/exp06_meroitic_interlinear_reader/readable_editions/`](experiments/exp06_meroitic_interlinear_reader/readable_editions/) | *Tests:* [`tests/test_meroitic_lab.py`](tests/test_meroitic_lab.py)

- **`strict_blind` Split-Wide Resolution (Zero Tier B Leakage):**

| Dataset / Monument (`strict_blind`) | Non-Lacuna Tokens | Tier A (Confirmed) | Tier B (Quarantined) | Tier C (`[?]-SUF` Parsed) | Tier D (Unresolved `[?]`) |
|---|---:|---:|---:|---:|---:|
| `explore_train` (312 texts) | 3,974 | **43.9%** | `0.0%` | **37.9%** | 18.2% |
| `blind_test_funerary` (67 unseen texts) | 1,323 | **40.8%** | `0.0%` | **35.6%** | 23.6% |
| `blind_test_royal` (18 royal texts) | 1,771 | **31.5%** | `0.0%` | **37.5%** | 31.1% |
| `REM 1003` (Akinidad, Hamadab) | 340 | **38.5%** | `0.0%` | **42.6%** | 18.8% |
| `REM 1044` (Taneyidamani, Barkal) | 722 | **31.2%** | `0.0%` | **30.2%** | 38.6% |
| `REM 0094` (Kharamadoye, Kalabsha) | 226 | **21.2%** | `0.0%` | **49.1%** | 29.6% |

- **Verification:** `python -m compileall -q src experiments tests` passes with zero errors; `python -m unittest discover -s tests -v` passes **11/11 tests** (Unicode round-trip, `□` lacuna-barrier isolation, split disjointness, zero cemetery leakage, `strict_blind` quarantine, CLI determinism).

---

## 3. Honest Epistemic Boundaries & What Would Break the Wall

1. **What is mathematically solved:** Unsupervised agglutinative morphology (`ROC-AUC = 0.90–0.93` blindly across genres), funerary formula parsing, quantitative Egyptian/Demotic loanword calibration (`LOO AUC = 0.973`), and statistically verified Northern East Sudanic affiliation on semantic-anchored Proto/Nile Nubian core vocabulary (`q = 0.025`) and Old Nubian suffixes (`q = 0.048`).
2. **Where the hard wall lies:** With only ~7,068 clean open tokens (~2,959 types, 75.9% hapax; 52.7% stem-level hapax even inside the 3 longest royal stelae) and **zero long Meroitic–Greek or Meroitic–Egyptian bilingual narrative stelae**, unanchored cross-lingual cognate search against Old Nubian hits the exact same `~0.73` false-positive ceiling as unrelated Basque (`0.736`) and Finnish (`0.741`).
3. **What could move the frontier next:** (a) Open digitization of the remaining ~256 closed *Meroitic Newsletter* / *REM* inscriptions (roughly doubling token volume), (b) structured bilingual comparison of Meroitic royal narratives against contemporaneous **Napatan Egyptian royal annals** (e.g., Nastasen, Harsiyotef) to supply structural clause-level semantic anchors, and (c) full Proto-Northern East Sudanic regular sound-change matrices incorporating Nara, Taman, and Nyima alongside Proto-Nubian.
