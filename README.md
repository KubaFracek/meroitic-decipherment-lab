[Ancient Scripts Hub](https://github.com/KubaFracek/ancient-scripts-decipherment-lab) / **Meroitic (`EXP00`–`EXP32`)**

# Meroitic Computational Decipherment Laboratory (`meroitic-decipherment-lab`)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Corpus](https://img.shields.io/badge/Clean_Corpus-428_Inscriptions_%7C_8%2C110_Tokens-1F4E79)
![Blind Morphology](https://img.shields.io/badge/Blind_Morphology_AUC-0.933_Funerary_%7C_0.902_Royal-2A7B6F)
![Phylogeny](https://img.shields.io/badge/15--Lang_Showdown-Dongolawi_%231_z%3D%2B3.66%2C_q%3D0.0075-B8841B)
![Tests](https://img.shields.io/badge/Unit_Tests-31%2F31_Passing-2E7D32)
![Experiments](https://img.shields.io/badge/Experiments-EXP00–EXP32_(5_Waves)-A63A2B)
![License](https://img.shields.io/badge/Code_License-MIT-blue)

**By [Jakub Frąckiewicz](https://github.com/KubaFracek)** · *Part of the [Ancient Scripts Decipherment Lab](https://github.com/KubaFracek/ancient-scripts-decipherment-lab) series (5th laboratory alongside Khitan Small Script, Minoan Linear A, Byblos Script, and Rongorongo).*

> **Academic PDF Monograph (Full English, Monochrome Academic Layout):**  
> **[Download / Read `Meroitic_Decipherment_Lab_Monograph_EXP00_EXP32.pdf`](Meroitic_Decipherment_Lab_Monograph_EXP00_EXP32.pdf)** (13 pages, LaTeX-*booktabs* monochrome typography with high-DPI charts and genuine `Noto Sans Meroitic` glyphs).

---

## What Was Done Here (Plain-Language Overview)

The **Meroitic language** of the Kingdom of Kush (ancient Sudan, ~300 BCE – 400 CE; Unicode `U+10980–U+109FF`) is one of antiquity's most important partially deciphered languages. F. Ll. Griffith deciphered its 23-sign script phonetically in 1911, so we can *pronounce* Meroitic inscriptions — yet while funerary epitaphs follow rigid formulas, the long **royal narrative stelae** (`REM 1003` Akinidad, `REM 1044` Taneyidamani, `REM 0094` Kalabsha) remain roughly **75–80% untranslated**.

This repository is a **fully reproducible, zero-leakage computational laboratory (`EXP00`–`EXP32`, 5 experimental waves)** designed to test exactly how far pure mathematics, blind statistical holdouts, historical comparanda, and negative-control testing can push Meroitic decipherment — **without ever hallucinating translations**.

### Five Concrete Things We Built & Proved Statistically (`BH-FDR q < 0.05`)

1. **Audited and Eliminated ~98% Synthetic Data Leakage (`EXP00`, `EXP27`):**
   - Auditing prior computational work (Otten & Anastasopoulos, ACL ALP 2025) revealed that their 18,090-line training corpus (`mero-corpus.txt`) is ~98% synthetically duplicated via name-swapping (~27× copies of the same epitaphs).
   - We built a **100% clean, zero-augmentation epigraphic corpus** (`v1`: **397** unique inscriptions / **7,068** clean tokens → `v5`: **428** unique inscriptions / **8,110** clean tokens, `+14.74%`), enforcing explicit stone-lacuna barriers (`□`) so no model ever forms artificial word pairs across damaged rock, and locking a **frozen site-disjoint blind split** (`data/processed/splits.json`, `seed=20261215`) *before* writing any model.
2. **Unsupervised Cross-Genre Agglutinative Morphology (`EXP01`, `EXP02`, `EXP10`, `EXP25`):**
   - Trained *strictly* on funerary epitaphs (`explore_train`), our unsupervised branching-entropy + PPMI segmenter detects true `stem | suffix` boundaries blindly at **`ROC-AUC = 0.9331`** on unseen cemeteries (`blind_test_funerary`) and **`ROC-AUC = 0.9023`** on royal stelae (`blind_test_royal`, both `q = 0.0010`), despite an **`89.85%` royal OOV rate**.
   - Extended into `MeroiticMorphV2` (prefixes, enclitics, allographs, conservative compounds with only `0.0%–1.6%` false-positive anchoring on Basque, Finnish, and Swahili) and uncovered that word-initial `ps-` (`psho`, `psoh`, `psih`, `psxrk`) is predominantly the **native Meroitic causative/benefactive verbal prefix**, not the Egyptian article `pꜣ-`.
3. **Resolved the Rilly (NES) vs. Rowan (Afro-Asiatic) Debate in a 15-Language Blind Showdown (`EXP04`, `EXP08`, `EXP16`, `EXP18`, `EXP19`, `EXP22`):**
   - Independently replicated **Kirsty Rowan's (2006) homorganic OCP constraint** blindly across all three splits (`O/E = 0.653 / 0.609 / 0.694`, `q = 0.0010`), and trained a pure phonotactic classifier separating native NES stems from Egyptian loanwords (`LOO ROC-AUC = 0.8396, p = 0.0010`; `/p/` occurs in `40%` of Egyptian loans vs `0%` of native NES roots).
   - Ranked **15 languages** blindly on the non-Egyptian core lexicon: **ranks `#1–#6` are ALL Nubian (Claude Rilly's Northern East Sudanic family)** — led by **Dongolawi (`z = +3.66, q = 0.0075`)**, **Proto-Nubian (`z = +3.47, q = 0.0075`)**, **Kenzi (`z = +2.79, q = 0.030`)**, and **Nobiin (`z = +2.75, q = 0.030`)** — while **every Afro-Asiatic language failed** and **Beja finished dead last at `#15` (`z = -1.43, q = 0.922`)**, alongside Basque, Finnish, and Swahili.
   - Fusing 4 independent channels (EM phonology + POS + 5-branch Pan-Nubian + PPMI-SVD) boosted blind cognate retrieval **Top-3 from `29.2%` to `75.0%`** (`q = 0.016`), and adjudicated **62 scholarly contested glosses** (`11/26` corpus-attested Rilly proposals corroborated with zero contradictions, notably `mlo` *"good"* and `mte` *"child/page"*).
4. **Calibrated Egyptian/Demotic Loanwords & Clean Zero-Augmentation Procrustes Alignment (`EXP03`, `EXP13`, `EXP24`, `EXP30`):**
   - Late Egyptian/Demotic → Meroitic loanword calibration achieved **`LOO ROC-AUC = 0.9727`**, **Top-1 = `80%`**, **Top-3 = `90%` (`p = 0.0010`)**, with **`14/71`** unconfirmed candidates clearing a strict extreme-value `max-of-500` Basque+Finnish null (`q = 0.0051`).
   - Gap-safe PPMI-SVD embeddings classify semantic fields blindly (`title AUC = 0.905`, `kinship = 0.851`, `verb = 0.779`) and align cleanly via LOO Orthogonal Procrustes to **Middle/Late Egyptian AES** at **`AUC = 0.7422, Top-3 = 50.0%, q = 0.0060`** on `v1` (`AUC = 0.6444, p = 0.020` on `v5`), beating Basque (`0.28`) and Finnish (`0.53`).
5. **Deterministic Interlinear Reader `v5` & Complete Untruncated Royal Editions (`EXP06`, `EXP14`, `EXP20`, `EXP23`, `EXP31`):**
   - Built `src/meroitic_reader.py` (`v5_ps_napatan`) with **contextual homograph WSD (`15/15 = 100%` gold accuracy)**, zero-leakage syntactic onomastic slot detection, native `ps-` verbal prefix parsing (`73` tokens parsed in `blind_test_funerary`), and strict `Tier B = 0` quarantine in `strict_blind` mode.
   - Reaches **`58.13%` Tier A / `82.24%` Tier A+C** on unseen funerary cemeteries, and generates **complete, untruncated SOV interlinear editions** for **all 490 words of `REM 1003`** (`54.49%` Tier A / `77.76%` A+C) and **all 234 words of `REM 0094`** (`32.48%` Tier A / `70.94%` A+C).

---

### Brutally Honest Epistemic Ceiling: What Did *Not* Break Through (Zero Hallucinations)

We explicitly report **negative results** wherever strict negative controls block statistical proof:

- **Newly proven unanchored royal words passing all BH-FDR gates (`EXP04`, `EXP25`, `EXP28`, `EXP29`, `EXP30`): `0`.**
- **Napatan Royal Annals DTW (`EXP28`):** Extracting 5 public-domain Egyptian-language Napatan royal annals (Budge 1912: Piye, Tanwetamani, Aspelta, Harsiyotef, Nastasen) confirms high **macro thematic overlap (`cos = 0.77–0.95`)** with `REM 1003/1044/0094`, but **`0/15`** pairs pass linear 8-block DTW BH-FDR (`q ≥ 0.824`) because Meroitic royal stelae use cyclic campaign-and-booty loops.
- **Non-`ps-` Bayesian EM + 1-to-1 Optimal Transport (`EXP29`):** After removing `12` native `ps-` verbal stems, Pan-NES significantly beats Swahili (`q = 0.003`) and Basque (`q = 0.020`) on 64 unknown stems, **but fails to beat Finnish (`z = +0.33, q = 0.372`)** because short 2–3 consonant skeletons collide by chance with Finnish CV/CVC roots. Our global negative-control gate holds firm: **`0` hallucinated Tier B glosses**.
- **Why this ceiling exists:** With ~71% stem-level hapax (mostly unique personal names and local toponyms) and fewer than twenty long royal narratives, unanchored single-word decipherment hits an **information-theoretic wall** that requires either a royal bilingual stela or a much larger digitized royal narrative corpus.

---

## Quick Navigation & Reports

- **Full English Monochrome Academic PDF:** [`Meroitic_Decipherment_Lab_Monograph_EXP00_EXP32.pdf`](Meroitic_Decipherment_Lab_Monograph_EXP00_EXP32.pdf)
- **Wave Monographs:** [Wave 1 (`REPORT.md`)](REPORT.md) · [Wave 2 (`REPORT_WAVE2_BREAKTHROUGH.md`)](REPORT_WAVE2_BREAKTHROUGH.md) · [Wave 3 (`REPORT_WAVE3_BREAKTHROUGH.md`)](REPORT_WAVE3_BREAKTHROUGH.md) · [Wave 4 (`REPORT_FINAL_CEILING_EXP22_27.md`)](REPORT_FINAL_CEILING_EXP22_27.md) · [Wave 5 (`REPORT_WAVE5_EXP27_32.md`)](REPORT_WAVE5_EXP27_32.md)
- **Complete Interlinear Royal Editions (`strict_blind`, `Tier B = 0`):**
  - [`REM 1003` Akinidad — Complete 490 words (`v5`)](experiments/exp31_reader_v5_and_complete_rem1003_edition/readable_editions_v5/rem_1003_complete_490w_v5.md)
  - [`REM 0094` Kalabsha — Complete 234 words (`v5`)](experiments/exp31_reader_v5_and_complete_rem1003_edition/readable_editions_v5/rem_0094_complete_234w_v5.md)
  - [`REM 1044` Taneyidamani — Opening 150 words (`v5`)](experiments/exp31_reader_v5_and_complete_rem1003_edition/readable_editions_v5/rem_1044_opening_150w_v5.md)
- **Provenance & Licenses:** [`NOTICE`](NOTICE) · [`LICENSE`](LICENSE) · [`CITATION.cff`](CITATION.cff) · [`MANIFEST.sha256`](MANIFEST.sha256)

---

## Visual Plates (`Noto Sans Meroitic`, SIL OFL 1.1)

![Plate 1: Meroitic Script Primer & Morphological Anatomy](assets/plate1_meroitic_script_primer_and_morphology.png)

![Plate 2: Blind NES / Old Nubian Validation & Royal Stelae Frontier](assets/plate2_blind_nes_validation_and_royal_frontier.png)

![Plate 3: Wave 2 Multi-Methodology Breakthrough (EXP08–EXP14)](assets/plate3_wave2_breakthrough_frontier.png)

![Plate 4: Wave 3 Breakthrough — EM Sound Laws, 4-Channel Retrieval, Conflict Trial & SOV Reading](assets/plate4_wave3_multichannel_and_sov_reading.png)

![Plate 5: Wave 4 Ultimate Ceiling — 15-Language Showdown, Rowan OCP, Clean Procrustes & WSD v4](assets/plate5_wave4_ultimate_ceiling.png)

![Plate 6: Wave 5 External Scaling, Napatan Parallels, Non-ps Bayesian EM & Complete REM 1003 Reader v5](assets/plate6_wave5_napatan_and_scaling.png)

---

## Complete Experiment Architecture (`EXP00`–`EXP32`, `seed=20261215`)

| Wave | Experiments | Core Research Question | Headline Verified Metric / Negative-Control Audit |
| :--- | :--- | :--- | :--- |
| **Wave 1** | `EXP00`–`EXP07` | Clean corpus, frozen splits, morphology, Egyptian calibration, blind NES, Reader `v1` | **397** clean texts / **7,068** tok. (98% synthetic augmentation rejected); blind morph **AUC = 0.933 / 0.902** (`q = 0.001`); Egyptian **AUC = 0.973** (`14/71` past `max-of-500`); Proto-Nubian `z = +2.61, q = 0.025` |
| **Wave 2** | `EXP08`–`EXP15` | Proto-NES sound laws, Pan-NES, `MorphV2`, POS+NES, royal architecture, PPMI-SVD | `MorphV2` (`0.0–1.6%` FP on Basque/Finnish/Swahili); clean PPMI-SVD classifies `title` (`0.905`), `kinship` (`0.851`), `verb` (`0.779`) |
| **Wave 3** | `EXP16`–`EXP21` | Position-weighted EM, multi-witness FHN, 4-channel retrieval, 62-word conflict trial, SOV `v3` | 4-channel Pan-Nubian **Top-3 = 75.0%** (`q = 0.016`) vs null controls; **11/26** contested glosses corroborated (`mlo`, `mte`); full FHN `REM 1003` (490w) & `REM 0094` (234w) |
| **Wave 4** | `EXP22`–`EXP26` | Rilly vs. Rowan (OCP + 15-lang showdown), WSD, clean Procrustes AES, KELLIA screen | Rowan OCP confirmed (`q = 0.001`) + Rilly NES **`#1–#6`** (Dongolawi `z = +3.66, q = 0.0075`; Beja `#15`); WSD **`15/15`**; Procrustes **`AUC = 0.742, q = 0.006`**; native `ps-` prefix discovery |
| **Wave 5** | `EXP27`–`EXP32` | Scaling `v5`, Napatan annals (Budge 1912), non-`ps-` EM + OT, Procrustes `v5`, Reader `v5` | **428** texts / **8,110** tok. (`+14.74%`, 0 leakage); Napatan macro `cos = 0.77–0.95` (`0/15` DTW); EM gate `FAIL` (`0` hallucinations); Reader `v5` (**82.2%** funerary, full **490w `REM 1003`** & **234w `REM 0094`**); **31/31 tests OK** |

---

## Quickstart & Reproducibility

```bash
pip install -r requirements.txt

# 1. Run deterministic interlinear Reader v5 on COMPLETE REM 1003 (FHN 490w) with Napatan zone tags
python -m src.meroitic_reader --rem "REM 1003" --witness fhn --max-tokens 0 --strict-blind --translate --napatan-zones

# 2. Parse any custom Meroitic passage (including native ps- verbal prefix & WSD)
python -m src.meroitic_reader --text "wos asori ato mhe pshrkete" --strict-blind --translate

# 3. Verify syntax integrity & all 31 anti-leakage / lacuna-barrier / negative-control unit tests
python -m compileall -q -f src experiments tests run_all.py
python -m unittest discover -s tests -v

# 4. Reproduce the entire 33-experiment pipeline (EXP00–EXP32, deterministic seed=20261215)
python run_all.py
```

---

## Repository Structure

```text
meroitic-decipherment-lab/
├── src/                                  # Core codec, stats (BH-FDR/AUC), NES transducer, MorphV2, Reader v5 CLI
├── data/
│   ├── raw/                              # Open comparanda (CND, ASJP, KELLIA, AES, Budge 1912 PD, Basque/Finnish/Swahili UD)
│   └── processed/                        # Clean corpora (v1 & v5), frozen splits.json, lexicons, experiment artifacts
├── experiments/exp00_... to exp32_.../   # All 33 self-contained reproducible scripts + metrics.json + notes.md + editions
├── assets/                               # Noto Sans Meroitic (SIL OFL) + 6 publication PNG plates
├── tests/test_meroitic_lab.py            # 31 automated unit tests (zero leakage, lacuna barriers, WSD, ps-, controls)
├── Meroitic_Decipherment_Lab_Monograph_EXP00_EXP32.pdf  # Complete 12-page monochrome English academic monograph
├── REPORT*.md                            # Wave 1–5 technical monographs
├── run_all.py                            # Deterministic one-command runner (EXP00–EXP32)
└── LICENSE / NOTICE / CITATION.cff / MANIFEST.sha256
```

---

## License & Provenance

- **Code (`src/`, `experiments/`, `tests/`, `run_all.py`):** MIT License ([`LICENSE`](LICENSE)).
- **Original Plates & Monograph (`assets/plate*.png`, `REPORT*.md`, `Meroitic_Decipherment_Lab_Monograph_EXP00_EXP32.pdf`):** CC BY 4.0.
- **Third-Party Data, Lexicons, Controls & Font:** Every third-party open dataset and the bundled `Noto Sans Meroitic` font carries explicit license attribution in [`NOTICE`](NOTICE). Zero copyrighted third-party PDFs are stored in this repository.
