# EXP01 — Unsupervised Agglutinative Morphology & Suffix Segmentation

- **Zero-leakage training:** Left/Right branching entropy and suffix-stem PPMI fitted **exclusively** on `explore_train` (3,974 tokens, 1,611 types).
- **Unsupervised suffix discovery (post-hoc audit against Rilly & de Voogt 2012):**
  - Top-10 induced suffix precision: **80.0%**
  - Top-20 induced suffix precision: **65.0%**
  - Top induced suffixes: `-li`, `-ye`, `-l`, `-leb`, `-lo`, `-se`, `-to`, `-bxte`, `-k`, `-te`, `-r`, `-lowi`
- **Blind Test — Funerary Cemeteries (`blind_test_funerary`, unseen Faras/Shablul):**
  - Internal stem|suffix boundary ROC-AUC = **0.9331** (perm p = 0.0010, BH q = 0.0010)
  - Grammatical suffix vs non-suffix ending ROC-AUC = **0.8873** (perm p = 0.0010, BH q = 0.0010)
- **Blind Test — Royal Stelae (`blind_test_royal`, incl. REM 1003, REM 1044, REM 0094):**
  - Internal stem|suffix boundary ROC-AUC = **0.9023** (perm p = 0.0010, BH q = 0.0010)
  - Grammatical suffix vs non-suffix ending ROC-AUC = **0.8168** (perm p = 0.0010, BH q = 0.0010)
