# Meroitic

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25842352.svg)](https://doi.org/10.5281/zenodo.25842352)

![Meroitic · Kush · Ancient Scripts lab 04](assets/collection.png)

[All five labs](https://github.com/KubaFracek/ancient-scripts-decipherment-lab) · [Illustrated guide](assets/plate1_meroitic_script_primer_and_morphology.png) · [Research report](REPORT_WAVE5_EXP27_32.md) · [Monograph (PDF)](Meroitic_Decipherment_Lab_Monograph_EXP00_EXP32.pdf) · [Run locally](#run-locally)

## Which word endings recur in funerary and royal texts?

The script can be sounded out, but many words remain difficult to interpret. The lab learns recurring endings from funerary texts and checks how often they also appear in royal inscriptions.

**428 inscriptions** · [Study notes](experiments/exp01_morphology_and_suffix_segmentation/notes.md) · [Experiments](experiments/) · [Cite this lab](CITATION.cff)

## What the evidence shows

In the [first segmentation experiment](experiments/exp01_morphology_and_suffix_segmentation/notes.md), eight of the ten highest-ranked endings match the study’s reference list. The [expanded corpus](experiments/exp27_open_epigraphic_scaling_v5/notes.md) contains 428 inscriptions. The early experiment used a smaller dataset.

The [latest report](REPORT_WAVE5_EXP27_32.md) separates vocabulary supported by external evidence from tentative suggestions. A recurring ending can be detected even when the word’s meaning is uncertain.

## Editions

- [`REM 1003` Akinidad — Complete 490 words (`v5`)](experiments/exp31_reader_v5_and_complete_rem1003_edition/readable_editions_v5/rem_1003_complete_490w_v5.md)
- [`REM 0094` Kalabsha — Complete 234 words (`v5`)](experiments/exp31_reader_v5_and_complete_rem1003_edition/readable_editions_v5/rem_0094_complete_234w_v5.md)
- [`REM 1044` Taneyidamani — Opening 150 words (`v5`)](experiments/exp31_reader_v5_and_complete_rem1003_edition/readable_editions_v5/rem_1044_opening_150w_v5.md)

**Reports** · [Wave 1 (`REPORT.md`)](REPORT.md) · [Wave 2 (`REPORT_WAVE2_BREAKTHROUGH.md`)](REPORT_WAVE2_BREAKTHROUGH.md) · [Wave 3 (`REPORT_WAVE3_BREAKTHROUGH.md`)](REPORT_WAVE3_BREAKTHROUGH.md) · [Wave 4 (`REPORT_FINAL_CEILING_EXP22_27.md`)](REPORT_FINAL_CEILING_EXP22_27.md) · [Wave 5 (`REPORT_WAVE5_EXP27_32.md`)](REPORT_WAVE5_EXP27_32.md)

## Illustrated guide

[![Meroitic sign forms and examples](assets/plate1_meroitic_script_primer_and_morphology.png)](assets/plate1_meroitic_script_primer_and_morphology.png)

<details>
<summary>Browse plates 2–6</summary>

- [2 · Royal stelae](assets/plate2_blind_nes_validation_and_royal_frontier.png)
- [3 · Language comparisons](assets/plate3_wave2_breakthrough_frontier.png)
- [4 · Reading clauses](assets/plate4_wave3_multichannel_and_sov_reading.png)
- [5 · Context and word senses](assets/plate5_wave4_ultimate_ceiling.png)
- [6 · Napatan parallels](assets/plate6_wave5_napatan_and_scaling.png)

</details>

<details>
<summary>Experiments by wave</summary>

| Wave | Experiments | Core Research Question | Reported results and controls |
| :--- | :--- | :--- | :--- |
| **Wave 1** | `EXP00`–`EXP07` | Clean corpus, frozen splits, morphology, Egyptian calibration, blind NES, Reader `v1` | **397** clean texts / **7,068** tok. (98% synthetic augmentation rejected); blind morph **AUC = 0.933 / 0.902** (`q = 0.001`); Egyptian **AUC = 0.973** (`14/71` past `max-of-500`); Proto-Nubian `z = +2.61, q = 0.025` |
| **Wave 2** | `EXP08`–`EXP15` | Proto-NES sound laws, Pan-NES, `MorphV2`, POS+NES, royal architecture, PPMI-SVD | `MorphV2` (`0.0–1.6%` FP on Basque/Finnish/Swahili); clean PPMI-SVD classifies `title` (`0.905`), `kinship` (`0.851`), `verb` (`0.779`) |
| **Wave 3** | `EXP16`–`EXP21` | Position-weighted EM, multi-witness FHN, 4-channel retrieval, 62-word conflict trial, SOV `v3` | 4-channel Pan-Nubian **Top-3 = 75.0%** (`q = 0.016`) vs null controls; **11/26** contested glosses corroborated (`mlo`, `mte`); full FHN `REM 1003` (490w) & `REM 0094` (234w) |
| **Wave 4** | `EXP22`–`EXP26` | Rilly vs. Rowan (OCP + 15-lang comparison), WSD, clean Procrustes AES, KELLIA screen | Rowan OCP confirmed (`q = 0.001`) + Rilly NES **`#1–#6`** (Dongolawi `z = +3.66, q = 0.0075`; Beja `#15`); WSD **`15/15`**; Procrustes **`AUC = 0.742, q = 0.006`**; native `ps-` prefix discovery |
| **Wave 5** | `EXP27`–`EXP32` | Scaling `v5`, Napatan annals (Budge 1912), non-`ps-` EM + OT, Procrustes `v5`, Reader `v5` | **428** texts / **8,110** tok. (`+14.74%`, 0 leakage); Napatan macro `cos = 0.77–0.95` (`0/15` DTW); EM gate `FAIL` (`0` hallucinations); Reader `v5` (**82.2%** funerary, full **490w `REM 1003`** & **234w `REM 0094`**); **31/31 tests OK** |

</details>

## Run locally

Use Python 3.10 or later in a fresh virtual environment. Install the [dependencies](requirements.txt) and run the commands from the repository root. Some scripts regenerate tracked outputs, so use a separate clone for comparisons.

```bash
python -m pip install -r requirements.txt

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

## License & Provenance

- **Code (`src/`, `experiments/`, `tests/`, `run_all.py`):** MIT License ([`LICENSE`](LICENSE)).
- **Original Plates & Monograph (`assets/plate*.png`, `REPORT*.md`, `Meroitic_Decipherment_Lab_Monograph_EXP00_EXP32.pdf`):** CC BY 4.0.
- **Third-Party Data, Lexicons, Controls & Font:** Every third-party open dataset and the bundled `Noto Sans Meroitic` font carries explicit license attribution in [`NOTICE`](NOTICE). Zero copyrighted third-party PDFs are stored in this repository.

[File checksums](MANIFEST.sha256)

---

[Ancient Scripts](https://github.com/KubaFracek/ancient-scripts-decipherment-lab) · [Jakub Frąckiewicz](https://github.com/KubaFracek/KubaFracek) · [Credits](NOTICE) · [Licence](LICENSE) · [Citation](CITATION.cff)
