"""EXP24: Zero-Augmentation Cross-Lingual Procrustes / VecMap Alignment Audit
(Direct Leak-Free Replication & Stress-Test of Otten & Anastasopoulos, ACL ALP 2025).

Otten & Anastasopoulos (2025) aligned Meroitic Word2Vec embeddings (trained on 18,090 ~98%
name-swapped lines) with Late Egyptian embeddings via VecMap / Procrustes.
Here we test whether **orthogonal Procrustes cross-lingual alignment** (`W = U V^T` from
`SVD(X_seed^T Y_seed)`) works on **100% clean, zero-augmentation, gap-safe (`□`-respecting)
PPMI-SVD embeddings**:
  - Source space: Clean 397-inscription Meroitic PPMI-SVD (`EXP13`, lemmatized via `EXP10`)
  - Target space: Clean Egyptian PPMI-SVD built from `data/raw/middle_egyptian_aes.txt` (AES)
    AND from `data/raw/eu_bdt-ud-train.conllu` (Basque negative control) & `fi_tdt-ud-train.conllu` (Finnish control).
  - Strict Leave-One-Out (LOO) evaluation over all shared bilingual anchor pairs:
    measures LOO cosine similarity, Top-1/Top-3/MRR, ROC-AUC, and 1,000-permutation p-value!
"""

from __future__ import annotations

import collections
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_morph_v2 import MeroiticMorphV2
from src.stats_utils import bh_fdr, perm_pvalue, roc_auc_score
from experiments.exp13_ppmi_svd_semantic_propagation.run import build_clean_ppmi_svd

SEED = 20261215
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent


def build_text_ppmi_svd(sentences: List[List[str]], min_freq: int = 2, window: int = 3, dim: int = 16) -> Tuple[List[str], np.ndarray]:
    counts = collections.Counter(w for s in sentences for w in s)
    vocab = [w for w, c in counts.most_common() if c >= min_freq]
    v2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    cooc = np.zeros((V, V), dtype=float)
    for seg in sentences:
        n = len(seg)
        for i in range(n):
            wi = seg[i]
            if wi not in v2i:
                continue
            ii = v2i[wi]
            for j in range(max(0, i - window), min(n, i + window + 1)):
                if i != j and seg[j] in v2i:
                    cooc[ii, v2i[seg[j]]] += 1.0 / abs(i - j)
    total = float(cooc.sum()) or 1.0
    rs = cooc.sum(axis=1, keepdims=True)
    cs = cooc.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log2((cooc * total) / (rs * cs + 1e-12) + 1e-12)
    ppmi = np.maximum(0.0, pmi)
    u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
    k = min(dim, u.shape[1])
    emb = u[:, :k] * np.sqrt(np.maximum(s[:k], 1e-9))
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    return vocab, emb


def load_egyptian_aes_sentences() -> List[List[str]]:
    sents = []
    for ln in (RAW_DIR / "middle_egyptian_aes.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        toks = []
        for raw in ln.strip().split():
            t = re.sub(r"[^a-zA-Zꜣꜥḥḫẖšṯḏỉ]", "", raw).lower()
            if len(t) >= 1:
                toks.append(t)
        if len(toks) >= 2:
            sents.append(toks)
    return sents


def load_ud_sentences(path: Path, max_sents: int = 800) -> List[List[str]]:
    sents, cur = [], []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                if len(cur) >= 2:
                    sents.append(cur)
                cur = []
                if len(sents) >= max_sents:
                    break
                continue
            if ln[0] == "#":
                continue
            p = ln.rstrip("\n").split("\t")
            if len(p) >= 4 and "-" not in p[0] and "." not in p[0]:
                lem = p[2].lower().strip()
                if re.fullmatch(r"[a-zäöüáéíóúñ]+", lem):
                    cur.append(lem)
    return sents


def eval_loo_procrustes(
    pairs: List[Tuple[str, str]],
    m_v2i: Dict[str, int],
    m_emb: np.ndarray,
    t_v2i: Dict[str, int],
    t_emb: np.ndarray,
    rng: np.random.Generator,
    n_perm: int = 1000,
) -> Dict[str, Any]:
    """Strict Leave-One-Out Orthogonal Procrustes Evaluation."""
    valid = [(m, t) for m, t in pairs if m in m_v2i and t in t_v2i]
    # Deduplicate by Meroitic word
    seen_m = set()
    uniq = []
    for m, t in valid:
        if m not in seen_m:
            seen_m.add(m)
            uniq.append((m, t))
    n = len(uniq)
    if n < 5:
        return {"n_shared_anchors": n, "status": "insufficient_shared_anchors"}

    # Match dimensionalities cleanly
    d = min(m_emb.shape[1], t_emb.shape[1], 12)
    X = np.array([m_emb[m_v2i[m], :d] for m, _ in uniq])
    Y = np.array([t_emb[t_v2i[t], :d] for _, t in uniq])
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    Y = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)

    def _loo_diag_and_ranks(Xmat: np.ndarray, Ymat: np.ndarray) -> Tuple[float, List[int], List[float], List[float]]:
        true_cos, false_cos, ranks = [], [], []
        for i in range(n):
            mask = np.arange(n) != i
            # Orthogonal Procrustes W = U V^T minimizing ||X_tr W - Y_tr||_F
            U, _, Vt = np.linalg.svd(Xmat[mask].T @ Ymat[mask])
            W = U @ Vt
            pred = Xmat[i] @ W
            pred = pred / (np.linalg.norm(pred) + 1e-9)
            sims = Ymat @ pred
            true_cos.append(float(sims[i]))
            false_cos.extend(float(sims[j]) for j in range(n) if j != i)
            rk = list(np.argsort(-sims)).index(i) + 1
            ranks.append(rk)
        return float(np.mean(true_cos)), ranks, true_cos, false_cos

    obs_cos, ranks, tc, fc = _loo_diag_and_ranks(X, Y)
    auc = roc_auc_score([1] * len(tc) + [0] * len(fc), tc + fc)

    # 1,000 permutation null (shuffling Y rows before LOO Procrustes!)
    null_cos = []
    for _ in range(n_perm):
        Yp = Y[rng.permutation(n)]
        c_null, _, _, _ = _loo_diag_and_ranks(X, Yp)
        null_cos.append(c_null)
    p = perm_pvalue(obs_cos, null_cos, alternative="greater")

    return {
        "n_shared_anchors": n,
        "shared_pairs": uniq,
        "loo_mean_cosine": round(obs_cos, 4),
        "null_mean_cosine": round(float(np.mean(null_cos)), 4),
        "loo_roc_auc": round(auc, 4),
        "loo_top1_recall": round(sum(1 for r in ranks if r == 1) / n, 4),
        "loo_top3_recall": round(sum(1 for r in ranks if r <= 3) / n, 4),
        "loo_mrr": round(float(np.mean([1.0 / r for r in ranks])), 4),
        "perm_p": round(p, 6),
    }


def main() -> None:
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    lex_base = json.loads((PROCESSED_DIR / "meroitic_known_lexicon.json").read_text(encoding="utf-8"))
    morph_model = json.loads((PROCESSED_DIR / "exp01_morphology_model.json").read_text(encoding="utf-8"))

    confirmed_lex = {e["canonical"]: e for e in lex_base["lexical_entries"]}
    for e in lex_base["lexical_entries"]:
        for v in e.get("variants", []):
            confirmed_lex.setdefault(v, e)
    parser = MeroiticMorphV2(confirmed_lex, morph_model["all_suffix_scores"], include_consensus_variants=True)

    m_vocab, m_emb, _ = build_clean_ppmi_svd(corpus["inscriptions"], parser, min_freq=2, window=2, dim=16)
    m_v2i = {w: i for i, w in enumerate(m_vocab)}

    # Build clean Egyptian AES PPMI-SVD
    eg_sents = load_egyptian_aes_sentences()
    eg_vocab, eg_emb = build_text_ppmi_svd(eg_sents, min_freq=2, window=3, dim=16)
    eg_v2i = {w: i for i, w in enumerate(eg_vocab)}

    # Build Basque & Finnish PPMI-SVD controls
    eu_vocab, eu_emb = build_text_ppmi_svd(load_ud_sentences(RAW_DIR / "eu_bdt-ud-train.conllu", 800), min_freq=2, window=3, dim=16)
    eu_v2i = {w: i for i, w in enumerate(eu_vocab)}
    fi_vocab, fi_emb = build_text_ppmi_svd(load_ud_sentences(RAW_DIR / "fi_tdt-ud-train.conllu", 800), min_freq=2, window=3, dim=16)
    fi_v2i = {w: i for i, w in enumerate(fi_vocab)}

    # Confirmed bilingual semantic anchors (Meroitic <-> Middle/Late Egyptian AES transliterations)
    mero_egy_seeds = [
        ("qore",  "nsw"),      # king
        ("mk",    "nṯr"),      # god
        ("amni",  "jmn"),      # Amun
        ("wos",   "ꜣst"),      # Isis
        ("asori", "wsjr"),     # Osiris
        ("abr",   "z"),        # man
        ("kdi",   "ḥmt"),      # woman/wife
        ("ste",   "mwt"),      # mother
        ("ar",    "zꜣ"),       # son/boy
        ("kdise", "snt"),      # sister
        ("wide",  "sn"),       # brother
        ("at",    "t"),        # bread
        ("ato",   "mw"),       # water
        ("mlo",   "nfr"),      # good
        ("lh",    "wr"),       # great
        ("ant",   "ḥmnṯr"),    # priest
        ("ssor",  "zš"),       # scribe
        ("to",    "tꜣ"),       # earth/land
        ("l",     "rdj"),      # give
        ("pwrite","ꜥnḫ"),      # life
        ("mhe",   "ꜥšꜣ"),      # many/abundant
        ("ms",    "msj"),      # birth/sun
        ("npte",  "pr"),       # temple/house fallback check
    ]

    mero_eu_seeds = [
        ("qore", "errege"), ("mk", "jainko"), ("abr", "gizon"), ("kdi", "emakume"),
        ("ste", "ama"), ("ar", "haur"), ("wide", "anai"), ("ato", "ur"),
        ("mlo", "on"), ("lh", "handi"), ("mhe", "asko"), ("to", "lur"),
        ("l", "eman"), ("ked", "hil"), ("dm", "hartu"), ("are", "eman"),
        ("k", "ekarri"), ("sxe", "txiki"), ("pwrite", "bizi"), ("at", "ogi"),
    ]
    mero_fi_seeds = [
        ("qore", "kuningas"), ("mk", "jumala"), ("abr", "mies"), ("kdi", "nainen"),
        ("ste", "äiti"), ("ar", "lapsi"), ("wide", "veli"), ("ato", "vesi"),
        ("mlo", "hyvä"), ("lh", "suuri"), ("mhe", "paljon"), ("to", "maa"),
        ("l", "antaa"), ("ked", "tappaa"), ("dm", "ottaa"), ("k", "tuoda"),
        ("sxe", "pieni"), ("pwrite", "elämä"), ("at", "leipä"), ("yireqe", "etelä"),
    ]

    rng = np.random.default_rng(SEED)
    res_eg = eval_loo_procrustes(mero_egy_seeds, m_v2i, m_emb, eg_v2i, eg_emb, rng, n_perm=1000)
    res_eu = eval_loo_procrustes(mero_eu_seeds, m_v2i, m_emb, eu_v2i, eu_emb, rng, n_perm=1000)
    res_fi = eval_loo_procrustes(mero_fi_seeds, m_v2i, m_emb, fi_v2i, fi_emb, rng, n_perm=1000)

    ps = [res_eg.get("perm_p", 1.0), res_eu.get("perm_p", 1.0), res_fi.get("perm_p", 1.0)]
    qs = bh_fdr(ps)
    for r, q in zip((res_eg, res_eu, res_fi), qs):
        if "perm_p" in r:
            r["bh_q"] = round(q, 6)
            r["passes_bh_fdr_005"] = bool(q < 0.05)

    metrics = {
        "experiment": "exp24_clean_procrustes_alignment_audit",
        "seed": SEED,
        "meroitic_clean_vocab": len(m_vocab),
        "egyptian_aes_vocab": len(eg_vocab),
        "meroitic_to_egyptian_aes": res_eg,
        "meroitic_to_basque_control": res_eu,
        "meroitic_to_finnish_control": res_fi,
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "notes.md").write_text(
        "# EXP24 — Clean Zero-Augmentation Procrustes Alignment Audit (vs. Otten & Anastasopoulos 2025)\n\n"
        f"- **Meroitic -> Egyptian AES (clean, 0% augmentation):** `{res_eg}`\n"
        f"- **Meroitic -> Basque control:** `{res_eu}`\n"
        f"- **Meroitic -> Finnish control:** `{res_fi}`\n",
        encoding="utf-8",
    )
    print("EXP24 Meroitic -> Egyptian AES:", {k: v for k, v in res_eg.items() if k != "shared_pairs"})
    print("EXP24 Meroitic -> Basque ctrl: ", {k: v for k, v in res_eu.items() if k != "shared_pairs"})
    print("EXP24 Meroitic -> Finnish ctrl:", {k: v for k, v in res_fi.items() if k != "shared_pairs"})


if __name__ == "__main__":
    main()
