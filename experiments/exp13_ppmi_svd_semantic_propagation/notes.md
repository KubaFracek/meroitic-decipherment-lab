# EXP13 — Clean Gap-Safe PPMI-SVD Distributional Embeddings & Semantic-Field Propagation

- **Clean lemmatized PPMI-SVD space:** `391` stems (`freq >= 3`, strictly zero synthetic augmentation, zero cross-`□` windows).
- **Blind Leave-One-Out Semantic-Field Classification (`52` confirmed lemmas):**
  - Macro ROC-AUC = **0.6564**
  - Top-1 Multiclass Accuracy = **36.5%** vs. permutation null = **16.1%** (**`p = 0.0010`**)
- **Per-field LOO ROC-AUC (BH-FDR):**
  - `deity` (n=6): AUC = **0.4457** (p=0.6563, BH q=0.6563, pass=False)
  - `kinship` (n=7): AUC = **0.8508** (p=0.0020, BH q=0.0060, pass=True)
  - `noun_adj` (n=17): AUC = **0.4824** (p=0.6034, BH q=0.6563, pass=False)
  - `place` (n=7): AUC = **0.4762** (p=0.5654, BH q=0.6563, pass=False)
  - `title` (n=10): AUC = **0.9048** (p=0.0010, BH q=0.0060, pass=True)
  - `verb` (n=5): AUC = **0.7787** (p=0.0210, BH q=0.0420, pass=True)
