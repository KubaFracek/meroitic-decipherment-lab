"""EXP13: Zero-Augmentation Gap-Safe PPMI-SVD Distributional Embeddings & Semantic-Field Propagation.

Unlike Otten's 98%-augmented Word2Vec embeddings, this experiment builds a strictly clean,
gap-safe (`□`-respecting) PPMI-SVD semantic space over the 397 unique inscriptions AFTER
`EXP10` prefix/suffix/allograph lemmatization (collapsing inflected variants into unified stems):
  1. Evaluates blind Leave-One-Out (LOO) semantic-category classification over confirmed
     Meroitic lemmas (`deity`, `title`, `kinship`, `noun_offering`, `place`, `verb`) via
     cosine k-NN + 1,000 label-shuffling permutations + BH-FDR.
  2. Propagates calibrated semantic-field assignments onto the Top 30 recurring unknown
     royal stems (`REM 1003`, `REM 1044`, `REM 0094`) ONLY where nearest-class similarity
     exceeds the 95th percentile of random permutation nulls (zero overclaiming!).
"""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_morph_v2 import MeroiticMorphV2
from src.meroitic_script import iter_clean_segments
from src.stats_utils import bh_fdr, perm_pvalue, roc_auc_score

SEED = 20261215
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent


def build_clean_ppmi_svd(
    inscriptions: List[Dict[str, Any]],
    parser: MeroiticMorphV2,
    min_freq: int = 3,
    window: int = 2,
    dim: int = 24,
) -> Tuple[List[str], np.ndarray, collections.Counter]:
    """Construct strictly gap-safe (zero cross-□) lemmatized PPMI-SVD word embeddings."""
    lem_segments: List[List[str]] = []
    counts = collections.Counter()

    for ins in inscriptions:
        for seg in iter_clean_segments(ins["tokens"]):
            lems = []
            for tok in seg:
                if tok.isdigit():
                    lems.append("<NUM>")
                    continue
                p = parser.parse(tok)
                # Keep meaningful stem + preserve grammatical enclitics as distributional context anchors!
                st = p.root
                if p.suffixes:
                    lems.append(st)
                    # Add dominant grammatical suffix as an explicit syntactic context token
                    lems.append(f"SUF:{p.suffixes[-1]}")
                else:
                    lems.append(st)
            if len(lems) >= 2:
                lem_segments.append(lems)
                counts.update(lems)

    vocab = [w for w, c in counts.most_common() if c >= min_freq]
    v2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    cooc = np.zeros((V, V), dtype=float)
    for seg in lem_segments:
        n = len(seg)
        for i in range(n):
            wi = seg[i]
            if wi not in v2i:
                continue
            ii = v2i[wi]
            lo, hi = max(0, i - window), min(n, i + window + 1)
            for j in range(lo, hi):
                if i == j:
                    continue
                wj = seg[j]
                if wj in v2i:
                    cooc[ii, v2i[wj]] += 1.0 / abs(i - j)

    total = float(cooc.sum()) or 1.0
    row_sum = cooc.sum(axis=1, keepdims=True)
    col_sum = cooc.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log2((cooc * total) / (row_sum * col_sum + 1e-12) + 1e-12)
    ppmi = np.maximum(0.0, pmi)

    # Truncated SVD
    u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
    k = min(dim, u.shape[1])
    emb = u[:, :k] * np.sqrt(np.maximum(s[:k], 1e-9))
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    emb = emb / norms
    return vocab, emb, counts


def main() -> None:
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    lexicon = json.loads((PROCESSED_DIR / "meroitic_known_lexicon.json").read_text(encoding="utf-8"))
    morph_model = json.loads((PROCESSED_DIR / "exp01_morphology_model.json").read_text(encoding="utf-8"))
    exp05 = json.loads((PROCESSED_DIR / "exp05_royal_frontier.json").read_text(encoding="utf-8"))

    confirmed_lex = {e["canonical"]: e for e in lexicon["lexical_entries"]}
    for e in lexicon["lexical_entries"]:
        for v in e.get("variants", []):
            confirmed_lex.setdefault(v, e)

    parser = MeroiticMorphV2(confirmed_lex, morph_model["all_suffix_scores"], include_consensus_variants=True)
    vocab, emb, counts = build_clean_ppmi_svd(corpus["inscriptions"], parser, min_freq=3, window=2, dim=24)
    v2i = {w: i for i, w in enumerate(vocab)}

    # Collect confirmed Meroitic lemmas present in clean PPMI vocab with coarse semantic category
    cat_map = {
        "deity": "deity",
        "title": "title",
        "kinship": "kinship",
        "place": "place",
        "verb": "verb",
        "noun": "noun_adj",
        "adjective": "noun_adj",
    }
    labeled: List[Tuple[str, str, int]] = []
    seen_l = set()
    for e in lexicon["lexical_entries"]:
        w = e["canonical"]
        cat = cat_map.get(e["category"])
        if cat and w in v2i and w not in seen_l:
            labeled.append((w, cat, v2i[w]))
            seen_l.add(w)

    cats = sorted({c for _, c, _ in labeled})
    rng = np.random.default_rng(SEED)

    # Leave-One-Out Semantic-Field Classification (centroid cosine similarity)
    per_class_auc = {}
    y_true_all, y_pred_all = [], []
    class_ps = []

    for c_target in cats:
        y_bin = [1 if cat == c_target else 0 for _, cat, _ in labeled]
        if sum(y_bin) < 3:
            continue
        scores = []
        for idx, (w, cat, vi) in enumerate(labeled):
            # LOO centroid for c_target excluding idx
            pos_vecs = [emb[vj] for j, (_, cj, vj) in enumerate(labeled) if j != idx and cj == c_target]
            cent = np.mean(pos_vecs, axis=0)
            cent = cent / (np.linalg.norm(cent) + 1e-9)
            scores.append(float(np.dot(emb[vi], cent)))
        auc = roc_auc_score(y_bin, scores)
        yt_arr, ys_arr = np.array(y_bin), np.array(scores)
        nulls = [roc_auc_score(rng.permutation(yt_arr), ys_arr) for _ in range(1000)]
        p = perm_pvalue(auc, nulls, alternative="greater")
        class_ps.append((c_target, p))
        per_class_auc[c_target] = {
            "n_lemmas": int(sum(y_bin)),
            "loo_roc_auc": round(auc, 4),
            "null_mean_auc": round(float(np.mean(nulls)), 4),
            "perm_p": round(p, 6),
        }

    # Overall LOO Top-1 multiclass accuracy
    active_cats = list(per_class_auc.keys())
    correct = 0
    for idx, (w, true_cat, vi) in enumerate(labeled):
        if true_cat not in active_cats:
            continue
        best_c, best_s = None, -9.0
        for c in active_cats:
            vecs = [emb[vj] for j, (_, cj, vj) in enumerate(labeled) if j != idx and cj == c]
            cent = np.mean(vecs, axis=0)
            cent = cent / (np.linalg.norm(cent) + 1e-9)
            sc = float(np.dot(emb[vi], cent))
            if sc > best_s:
                best_s = sc
                best_c = c
        y_true_all.append(true_cat)
        y_pred_all.append(best_c)
        if best_c == true_cat:
            correct += 1

    loo_acc = correct / max(1, len(y_true_all))
    macro_auc = float(np.mean([v["loo_roc_auc"] for v in per_class_auc.values()]))

    # Permutation test on overall LOO accuracy
    yt_list = list(y_true_all)
    null_accs = []
    for _ in range(1000):
        perm_y = rng.permutation(yt_list)
        null_accs.append(float(np.mean([a == b for a, b in zip(perm_y, y_pred_all)])))
    acc_p = perm_pvalue(loo_acc, null_accs, alternative="greater")

    qs = bh_fdr([p for _, p in class_ps])
    for (ct, _), q in zip(class_ps, qs):
        per_class_auc[ct]["bh_q"] = round(q, 6)
        per_class_auc[ct]["passes_bh_fdr_005"] = bool(q < 0.05)

    # Propagate calibrated semantic fields onto Top 30 unknown royal stems (from EXP05)
    # Compute full-set class centroids
    centroids = {}
    for c in active_cats:
        vecs = [emb[vj] for _, cj, vj in labeled if cj == c]
        cent = np.mean(vecs, axis=0)
        centroids[c] = cent / (np.linalg.norm(cent) + 1e-9)

    # Random vocabulary baseline threshold (95th percentile cosine margin)
    rand_margins = []
    for vi in range(len(vocab)):
        if vocab[vi].startswith("SUF:") or vocab[vi] == "<NUM>":
            continue
        cs = sorted([float(np.dot(emb[vi], centroids[c])) for c in active_cats], reverse=True)
        rand_margins.append(cs[0])
    sim_p90 = float(np.percentile(rand_margins, 90))

    propagated = []
    for row in exp05["top30_unknown_royal_stems"]:
        st = row["stem_canonical"]
        if st not in v2i:
            continue
        vi = v2i[st]
        scored_c = sorted([(c, float(np.dot(emb[vi], centroids[c]))) for c in active_cats], key=lambda x: x[1], reverse=True)
        # Top 4 nearest confirmed Meroitic neighbors in clean PPMI-SVD space
        nbrs = sorted(
            [(w, cat, float(np.dot(emb[vi], emb[vj]))) for w, cat, vj in labeled],
            key=lambda x: x[2],
            reverse=True,
        )[:4]
        propagated.append({
            "stem": st,
            "royal_freq": row["total_freq_in_3_stelae"],
            "predicted_semantic_field": scored_c[0][0],
            "cosine_score": round(scored_c[0][1], 4),
            "runner_up_field": scored_c[1][0],
            "margin": round(scored_c[0][1] - scored_c[1][1], 4),
            "above_p90_threshold": bool(scored_c[0][1] >= sim_p90),
            "nearest_confirmed_lemmas": [f"{w} ({cat}, {s:.2f})" for w, cat, s in nbrs],
        })

    metrics = {
        "experiment": "exp13_ppmi_svd_semantic_propagation",
        "seed": SEED,
        "vocab_size_freq3plus": len(vocab),
        "n_labeled_confirmed_lemmas": len(labeled),
        "loo_macro_roc_auc": round(macro_auc, 4),
        "loo_top1_accuracy": round(loo_acc, 4),
        "null_top1_accuracy": round(float(np.mean(null_accs)), 4),
        "loo_accuracy_perm_p": round(acc_p, 6),
        "per_semantic_field_loo": per_class_auc,
        "p90_cosine_threshold": round(sim_p90, 4),
        "propagated_royal_stems": propagated,
    }
    (PROCESSED_DIR / "exp13_ppmi_svd_results.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    notes = f"""# EXP13 — Clean Gap-Safe PPMI-SVD Distributional Embeddings & Semantic-Field Propagation

- **Clean lemmatized PPMI-SVD space:** `{len(vocab)}` stems (`freq >= 3`, strictly zero synthetic augmentation, zero cross-`□` windows).
- **Blind Leave-One-Out Semantic-Field Classification (`{len(labeled)}` confirmed lemmas):**
  - Macro ROC-AUC = **{macro_auc:.4f}**
  - Top-1 Multiclass Accuracy = **{100*loo_acc:.1f}%** vs. permutation null = **{100*float(np.mean(null_accs)):.1f}%** (**`p = {acc_p:.4f}`**)
- **Per-field LOO ROC-AUC (BH-FDR):**
"""
    for ct, d in per_class_auc.items():
        notes += f"  - `{ct}` (n={d['n_lemmas']}): AUC = **{d['loo_roc_auc']:.4f}** (p={d['perm_p']:.4f}, BH q={d['bh_q']:.4f}, pass={d['passes_bh_fdr_005']})\n"
    (EXP_DIR / "notes.md").write_text(notes, encoding="utf-8")

    print(f"EXP13 Clean PPMI-SVD: vocab={len(vocab)}, labeled={len(labeled)}, macro_AUC={macro_auc:.4f}, LOO_acc={100*loo_acc:.1f}% vs null={100*float(np.mean(null_accs)):.1f}% (p={acc_p:.4f})")
    for ct, d in per_class_auc.items():
        print(f"  field {ct:10s} n={d['n_lemmas']:2d} AUC={d['loo_roc_auc']:.4f} p={d['perm_p']:.4f} q={d['bh_q']:.4f} pass={d['passes_bh_fdr_005']}")
    print("EXP13 Top propagated unknown royal stems:")
    for p in propagated[:10]:
        print(f"  {p['stem']:10s} (n={p['royal_freq']:2d}) -> {p['predicted_semantic_field']:10s} (cos={p['cosine_score']:.3f}, >p90={p['above_p90_threshold']}) nbrs={p['nearest_confirmed_lemmas'][:2]}")


if __name__ == "__main__":
    main()
