# Wave 2 Breakthrough Report (`EXP08`–`EXP15`): Multi-Methodology Attack on the Meroitic Royal Stelae Barrier

**Repository:** `meroitic-decipherment-lab` (`d:\Dev\BYBLOS\Meroitic`)  
**Frozen Splits:** Unchanged from Wave 1 (`data/processed/splits.json`, `seed=20261215`)  
**Negative Controls:** Three unrelated languages — **Basque** (UD-BDT, SOV agglutinative isolate), **Finnish** (UD-TDT, Uralic agglutinative), and **Swahili** (UD, Bantu prefixing) — evaluated under 1,000 Monte Carlo permutations + Benjamini-Hochberg FDR (`q < 0.05`).

![Plate 3: Wave 2 Multi-Methodology Breakthrough](assets/plate3_wave2_breakthrough_frontier.png)

---

## 1. Wave 1 → Wave 2 Scorecard: Where the Barrier Broke vs. Where the Information-Theoretic Ceiling Holds

| Methodology / Experiment | Wave 1 Baseline | Wave 2 Result (`EXP08`–`EXP14`) | Controls & BH-FDR Verdict |
|---|---|---|---|
| **Proto-NES Regular Sound Laws (`EXP08`)** | Raw Proto/Nile Nubian `z = +2.67` (`q = 0.021`) | **`z = +2.85, BH q = 0.0070`** (`Pan-Nubian All-8`: **`z = +2.55, q = 0.0385`**) | **BREAKTHROUGH** — Basque (`q=0.51`), Finnish (`q=0.52`), Swahili (`q=0.52`) all NULL |
| **11-Branch Pan-NES Phylogeny (`EXP09`)** | Single-language Old Nubian `onw` (`z = -0.32`, null) | **11-branch consensus `z = +2.21, Top-3 = 33.3%, q = 0.046`**; explains why `onw` (`z=+0.10`) lags `dgl` (`+2.51`), `pnu` (`+2.34`), `xnz` (`+1.98`), `fia` (`+1.96`), `mei` (`+1.64`) | **BREAKTHROUGH** — 3-lang control family sits at `Top-3 = 12.5%, q = 0.281` (NULL) |
| **Prefix + Compound + Enclitic + Allograph Parser (`EXP10`, `EXP14`)** | `strict_blind` Tier A: `REM 1003` **38.5%**, `REM 1044` **31.2%**, `REM 0094` **21.2%** | **`REM 1003`: 42.1%** (`79.7%` Tier A+C), **`REM 1044`: 39.5% (+8.3 pp!)**, **`REM 0094`: 24.8%** (`67.3%` A+C); `blind_test_royal`: **31.5% → 36.6%**; `blind_test_funerary`: **40.8% → 45.0%** | **BREAKTHROUGH** — Exact same parser gives **1.60%** FP on Basque (`13.5×`), **0.40%** on Finnish (`53.8×`), **0.00%** on Swahili (`BH q = 0.0010`) |
| **Clean Gap-Safe PPMI-SVD Semantic Fields (`EXP13`)** | No clean embeddings (Otten's 98%-augmented W2V rejected) | **LOO Top-1 = 36.5%** vs null `16.1%` (**`p = 0.0010`**); 3 fields pass BH-FDR: **`title` (`AUC=0.905, q=0.006`)**, **`kinship` (`AUC=0.851, q=0.006`)**, **`verb` (`AUC=0.779, q=0.042`)** | **BREAKTHROUGH** — Zero augmentation, strictly `□`-safe, yields distributional neighborhoods for unknown royal stems |
| **Narrative Architecture (`EXP12`)** | Unsegmented token stream | 5-zone narrative arcs + **16 shared lemmatized royal clauses** across 18 stelae (e.g., `REM 1044` 5,000-unit Napata endowment; `REM 0094` south/north geopolitical framing) | Structural progress; monotonic protocol-before-tally ordering test not significant (`p > 0.13`) due to interleaved royal epithets |
| **POS-Constrained Pan-Nubian Unanchored Royal Scan (`EXP11`)** | `EXP04 Test 3` (all-POS `onw`): **0** validated cognates (`q = 0.856`) | **Asymmetry uncovered:** NOUNs (`n=35`) still fail single-word controls (`0.735` vs Basque `0.785`/Finnish `0.797`); VERBs (`n=11`) edge out both (`0.696` vs `0.695/0.679`, underpowered `q=0.486`). Surfaces triple-convergent target **`qebe`** (`REM 1003`) | **HONEST INFORMATION-THEORETIC CEILING** — Global single-word gate remains NULL; `0` unanchored roots promoted to Tier A |

---

## 2. Detailed Breakthrough Findings

### A. Why Wave 1's Old Nubian Test Missed the Signal (`EXP08` & `EXP09`)
Modeling Meroitic's **inherent `/a/` alphasyllabary**, **invisible preconsonantal nasals** (`ktke = /kandake/`), and **Rilly's (2010) regular Proto-NES consonant shifts** (`*gʷ → b/q/w`, `*d → d/l/r`, `*s → s/t`) amplified the Proto/Nile Nubian signal from `z = +2.67 (q = 0.021)` to **`z = +2.85 (BH q = 0.0070)`** while keeping Basque, Finnish, and Swahili strictly null (`q > 0.50`). Disaggregating all 11 NES branches (`EXP09`) solved a major puzzle: medieval literary **Old Nubian (`onw`, `z = +0.10`)** suffered ~1,000 years of Christian Greek/Coptic substitution and lexical drift, whereas **Dongolawi (`z = +2.51`)**, **Proto-Nubian (`z = +2.34`)**, **Kenzi (`z = +1.98`)**, **Nobiin (`z = +1.96`)**, and **Midob (`z = +1.64`)** preserve the shared Northern East Sudanic lexical core far more faithfully.

### B. Cracking Prefixed Verbs, Compounds & Colon-Separated Enclitics (`EXP10` & `EXP14`)
Wave 1 suffix-only parsing missed three structural realities of royal cursive Meroitic:
1. **Prefixed Verbs:** Stripping `ye-`/`yi-`/`m-`/`ps-` exposes confirmed action verbs hidden inside `REM 1003` and `REM 1044`, notably **`yekedi` / `yeked`** (`ye-ked-i` = **"slay/kill"** directly adjacent to `abrsel` "men", `kdisel` "women", `arseli` "boys", and `tkk` "plunder" in Amanirenas's war stela!) and **`mkedo`** (`m-ked-o`).
2. **Colon-Separated Enclitics in Early Royal Cursive (`REM 1044`):** Early classic scribes in Gebel Barkal placed word dividers (`:`) *before* postpositions and determiners (`: l :`, `: li :`, `: leb :`, `: lw :`, `: wi :`, `: te :`, `: ke :`, `: se :`). Recognizing these standalone grammatical enclitics + **`amnpte`** ("Amun of Napata", 8× in `REM 1044`) + **`qorelh`** ("Great King", `REM 0094`) + **`pilqoyte`** ("in Philae", `REM 0094`) + **`armeyoseli`** ("Roman", `REM 1003`) lifted `strict_blind` Tier A coverage by **+8.3 pp on `REM 1044`**, **+5.1 pp across `blind_test_royal`**, and **+4.2 pp across unseen funerary cemeteries (`blind_test_funerary`)**, while keeping false positives on unrelated languages at **0.00%–1.60%** (`BH q = 0.0010`).

### C. Clean Distributional Semantic Fields & Triple-Convergent Frontier Targets (`EXP11` & `EXP13`)
Without a single synthetic line, lemmatized gap-safe **PPMI-SVD** (`EXP13`, 391 recurring stems) separates held-out confirmed Meroitic **`title` (`AUC = 0.905, q = 0.006`)**, **`kinship` (`AUC = 0.851, q = 0.006`)**, and **`verb` (`AUC = 0.779, q = 0.042`)** far above chance. Cross-referencing `EXP10` (morphology), `EXP13` (PPMI-SVD), and `EXP11` (POS-constrained Pan-Nubian sound laws) flags three concrete, falsifiable frontier targets for future epigraphy:
- **`qebe` (`qebesewi`, `REM 1003` line 29, 5× royal):** Verbal affix paradigm (`EXP10`) + nearest confirmed PPMI-SVD neighbor **`tkk` ("plunder/seize", `cos = 0.58`)** + #1 `EXP11` Pan-Nubian VERB match **`'to carry / carry off'`** (`pan = 0.777` vs. Basque `0.620` & Finnish `0.623`, `+0.154` margin, `BH q = 0.0018` vs multi-branch null), appearing directly between `tkk` ("plunder") and `abr 32 kdi 135` ("32 men, 135 women"). **Status:** High-priority research hypothesis (NOT Tier A proven, as global single-word VERB gate is underpowered at `n=11, q=0.486`).
- **`wte` (4× across all 3 royal stelae):** Nearest confirmed PPMI-SVD neighbors **`asr` ("meat/animal offering", `cos = 0.68`)** and **`xlbi` ("bull/cattle", `cos = 0.46`)** — candidate sacrificial/livestock term.
- **`seb` (25× in `REM 1003` & `REM 1044`):** Nearest confirmed PPMI-SVD neighbors **`teneke` ("west", `cos = 0.67`)** and **`adb` ("land/country", `cos = 0.41`)** — candidate territorial/spatial noun or verbal modifier.

---

## 3. Why the Remaining ~58–75% Lexical Barrier Is Information-Theoretic (Not Algorithmic)

After exhausting **six orthogonal computational paradigms** under strict negative controls (`EXP01`–`EXP14`), we can state a formal negative theorem for the open 397-inscription corpus:
- **Grammatical & structural decipherment is largely solved** (`64.4%–79.7%` of tokens on `REM 1003`, `REM 1044`, and `REM 0094` are now either lexically confirmed or morphologically segmented in `strict_blind` mode).
- **Unanchored phonetic-only lexical translation hits an irreducible noise floor** (`EXP04 Test 3` & `EXP11`): across ~4,000 years of phonological divergence and an open corpus where **52.7% of royal stems remain hapax legomena even after suffix stripping**, random single-word Basque (`0.785`) and Finnish (`0.797`) noun lexicons match unknown Meroitic nouns as closely as Pan-Nubian (`0.735`).
- **Breaking the final barrier requires new external data, not looser statistics:** specifically (1) open release of the ~256 closed *Meroitic Newsletter* / *REM* inscriptions to push royal stems out of the hapax regime, and (2) clause-level bilingual alignment with contemporaneous Napatan Egyptian royal annals or discovery of a Meroitic–Greek/Egyptian bilingual royal stela.
