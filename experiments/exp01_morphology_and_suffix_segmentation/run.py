"""EXP01: Unsupervised Agglutinative Morphology & Suffix Segmentation.

Fits STRICTLY on `explore_train` (zero leakage from `blind_test_funerary` or `blind_test_royal`):
  1. Computes Left/Right branching entropy (Harris 1955 / Tanaka-Ishii 2007) at every
     sign boundary of canonical Meroitic sign sequences (`split_into_signs`).
  2. Computes suffix-stem PPMI and productive suffix-paradigm breadth (`n_unique_stems`)
     to induce productive Meroitic suffixes & suffix chains (e.g. -l, -li, -se, -te,
     -ke, -lowi, -wi, -b, -leb, -o, -yi, -he/-xe) purely unsupervised.
  3. Blindly evaluates stem vs. grammatical-morpheme boundary separation on
     `blind_test_funerary` and `blind_test_royal` via ROC-AUC + 1,000 Monte Carlo
     permutations + BH-FDR.
"""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_script import split_into_signs
from src.stats_utils import bh_fdr, perm_pvalue, roc_auc_score

SEED = 20261215
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent


def shannon_entropy(counter: collections.Counter) -> float:
    total = sum(counter.values())
    if total <= 1:
        return 0.0
    h = 0.0
    for c in counter.values():
        p = c / total
        if p > 0:
            h -= p * math.log2(p)
    return h


def fit_unsupervised_morphology(train_tokens: List[str]) -> Dict[str, Any]:
    """Learn branching entropy tables and productive suffix inventory strictly from explore_train."""
    # Use type-level lexicon (min freq >= 1) and token-level counts from explore_train ONLY
    type_counts = collections.Counter(t for t in train_tokens if not t.isdigit() and len(split_into_signs(t)) >= 2)
    unique_words = sorted(type_counts.keys())

    # Build prefix -> next-sign counts (Right Branching Entropy)
    # and suffix -> prev-sign counts (Left Branching Entropy) over unique types
    right_next: Dict[Tuple[str, ...], collections.Counter] = collections.defaultdict(collections.Counter)
    left_prev: Dict[Tuple[str, ...], collections.Counter] = collections.defaultdict(collections.Counter)
    suffix_stems: Dict[Tuple[str, ...], Set[Tuple[str, ...]]] = collections.defaultdict(set)
    stem_suffixes: Dict[Tuple[str, ...], Set[Tuple[str, ...]]] = collections.defaultdict(set)
    suffix_tok_freq: collections.Counter = collections.Counter()
    stem_tok_freq: collections.Counter = collections.Counter()
    pair_tok_freq: collections.Counter = collections.Counter()

    # Also build a set of attested standalone stems in train
    train_sign_seqs = {tuple(split_into_signs(w)) for w in unique_words}

    for w, freq in type_counts.items():
        signs = tuple(split_into_signs(w))
        n = len(signs)
        # Right branching (prefix -> next sign or <END>)
        for k in range(1, n + 1):
            nxt = signs[k] if k < n else "<END>"
            right_next[signs[:k]][nxt] += 1
        # Left branching (suffix -> prev sign or <START>)
        for k in range(1, min(n, 6) + 1):
            suf = signs[n - k :]
            prv = signs[n - k - 1] if n - k > 0 else "<START>"
            left_prev[suf][prv] += 1
        # Stem + suffix splits (stem >= 2 signs, suffix 1..4 signs)
        for suf_len in range(1, min(5, n - 1)):
            stem = signs[: n - suf_len]
            suf = signs[n - suf_len :]
            if len(stem) >= 2:
                suffix_stems[suf].add(stem)
                stem_suffixes[stem].add(suf)
                suffix_tok_freq[suf] += freq
                stem_tok_freq[stem] += freq
                pair_tok_freq[(stem, suf)] += freq

    total_pairs = max(1, sum(pair_tok_freq.values()))

    # Score every candidate suffix (length 1..4 signs) by:
    #   LBE (left branching entropy over distinct preceding signs)
    #   + log2(1 + n_unique_stems)
    #   + standalone_stem_ratio (fraction of its stems also attested independently in explore_train)
    #   + mean positive PMI across attested (stem, suffix) pairs
    suffix_scores: List[Dict[str, Any]] = []
    for suf, stems in suffix_stems.items():
        n_stems = len(stems)
        if n_stems < 4:
            continue
        lbe = shannon_entropy(left_prev[suf])
        standalone_hits = sum(1 for st in stems if st in train_sign_seqs)
        standalone_ratio = standalone_hits / n_stems

        # Compute mean PPMI for this suffix across its stems
        ppmis = []
        p_suf = suffix_tok_freq[suf] / total_pairs
        for st in stems:
            p_st = stem_tok_freq[st] / total_pairs
            p_joint = pair_tok_freq[(st, suf)] / total_pairs
            if p_joint > 0 and p_st > 0 and p_suf > 0:
                pmi = math.log2(p_joint / (p_st * p_suf))
                ppmis.append(max(0.0, pmi))
        mean_ppmi = float(np.mean(ppmis)) if ppmis else 0.0

        # Combined productivity score (higher = stronger agglutinative grammatical suffix)
        # Note: LBE rewards suffixes attaching to phonologically diverse stems,
        # standalone_ratio rewards true separable agglutination, and log2(n_stems) rewards breadth.
        score = (
            0.40 * (lbe / 4.5)
            + 0.30 * min(1.0, math.log2(1 + n_stems) / 7.0)
            + 0.20 * standalone_ratio
            + 0.10 * min(1.0, mean_ppmi / 6.0)
        )
        suffix_str = "".join(suf)
        suffix_scores.append({
            "suffix": suffix_str,
            "signs": list(suf),
            "n_signs": len(suf),
            "n_unique_stems": n_stems,
            "token_freq": int(suffix_tok_freq[suf]),
            "left_branching_entropy": round(lbe, 4),
            "standalone_stem_hits": standalone_hits,
            "standalone_stem_ratio": round(standalone_ratio, 4),
            "mean_ppmi": round(mean_ppmi, 4),
            "productivity_score": round(score, 4),
        })

    suffix_scores.sort(key=lambda x: x["productivity_score"], reverse=True)

    # Also build right-branching entropy lookup for prefixes
    rbe_map = {"".join(k): round(shannon_entropy(v), 4) for k, v in right_next.items() if sum(v.values()) >= 2}
    lbe_map = {"".join(k): round(shannon_entropy(v), 4) for k, v in left_prev.items() if sum(v.values()) >= 2}
    suf_score_map = {s["suffix"]: s["productivity_score"] for s in suffix_scores}

    return {
        "n_train_tokens": len(train_tokens),
        "n_train_types": len(unique_words),
        "top_induced_suffixes": suffix_scores[:40],
        "all_suffix_scores": suf_score_map,
        "rbe_map": rbe_map,
        "lbe_map": lbe_map,
        "train_sign_seqs": {"".join(s) for s in train_sign_seqs},
    }


def segment_word_unsupervised(word: str, model: Dict[str, Any], threshold: float = 0.42) -> Dict[str, Any]:
    """Peel agglutinative suffix chains greedily right-to-left using ONLY explore_train statistics."""
    signs = split_into_signs(word)
    suf_scores = model["all_suffix_scores"]
    train_stems = model["train_sign_seqs"]
    rbe_map = model["rbe_map"]

    stem_signs = list(signs)
    peeled: List[str] = []

    # Iteratively peel up to 3 stacked suffixes (Meroitic: root + det + gen/loc/cop)
    for _ in range(3):
        if len(stem_signs) <= 2:
            break
        best_cut = None
        best_val = threshold
        for k in range(1, min(4, len(stem_signs) - 1) + 1):
            cand_suf = "".join(stem_signs[-k:])
            cand_stem = "".join(stem_signs[:-k])
            if len(stem_signs[:-k]) < 2:
                continue
            base = suf_scores.get(cand_suf, 0.0)
            if base <= 0:
                continue
            # Bonus if remaining stem is attested in train or has high right-branching entropy
            stem_bonus = 0.12 if cand_stem in train_stems else 0.0
            rbe_bonus = 0.08 * min(1.0, rbe_map.get(cand_stem, 0.0) / 3.0)
            val = base + stem_bonus + rbe_bonus
            if val > best_val:
                best_val = val
                best_cut = (k, cand_suf, round(val, 4))
        if best_cut is None:
            break
        k, cand_suf, _ = best_cut
        peeled.append(cand_suf)
        stem_signs = stem_signs[:-k]

    peeled.reverse()
    return {
        "word": word,
        "stem": "".join(stem_signs),
        "suffix_chain": peeled,
        "segmented": "-".join(["".join(stem_signs)] + peeled) if peeled else word,
    }


def evaluate_blind_split(
    split_name: str,
    tokens: List[str],
    model: Dict[str, Any],
    gold_suffix_set: Set[str],
    gold_root_set: Set[str],
    rng: np.random.Generator,
    n_perm: int = 1000,
) -> Dict[str, Any]:
    """Blind evaluation on a held-out split:
    1. Boundary ROC-AUC: for every word in the blind split that decomposes cleanly as
       `<known_gold_root> + <known_gold_suffix>` (unique types), score EVERY internal sign
       boundary using strictly `explore_train` features (RBE at prefix + LBE of suffix +
       train suffix productivity score). Positive class = true morphological boundary;
       Negative class = non-boundary internal sign positions.
    2. Suffix-vs-non-suffix ROC-AUC: among all recurring 1..4-sign word endings (freq >= 2)
       in the blind split, how well does the `explore_train` productivity score separate
       true Rilly/Griffith grammatical suffixes from non-morphemic word endings?
    3. 1,000 Monte Carlo label permutations for exact p-values.
    """
    rbe_map = model["rbe_map"]
    lbe_map = model["lbe_map"]
    suf_scores = model["all_suffix_scores"]

    unique_blind = sorted(set(t for t in tokens if not t.isdigit() and len(split_into_signs(t)) >= 3))

    # --- Task A: Internal Morphological Boundary Detection ---
    y_true_b: List[int] = []
    y_score_b: List[float] = []
    matched_words = 0

    for w in unique_blind:
        signs = split_into_signs(w)
        n = len(signs)
        # Find if word matches gold_root + gold_suffix (longest gold root first)
        true_boundary = None
        for cut in range(n - 1, 1, -1):
            pref = "".join(signs[:cut])
            suf = "".join(signs[cut:])
            if pref in gold_root_set and suf in gold_suffix_set:
                true_boundary = cut
                break
        if true_boundary is None:
            continue
        matched_words += 1
        for cut in range(1, n):
            pref = "".join(signs[:cut])
            suf = "".join(signs[cut:])
            score = (
                0.45 * suf_scores.get(suf, 0.0)
                + 0.30 * min(1.0, rbe_map.get(pref, 0.0) / 3.5)
                + 0.25 * min(1.0, lbe_map.get(suf, 0.0) / 4.5)
            )
            y_true_b.append(1 if cut == true_boundary else 0)
            y_score_b.append(score)

    boundary_auc = roc_auc_score(y_true_b, y_score_b) if y_true_b else 0.5
    null_b = []
    if y_true_b:
        yt_arr = np.array(y_true_b)
        ys_arr = np.array(y_score_b)
        for _ in range(n_perm):
            null_b.append(roc_auc_score(rng.permutation(yt_arr), ys_arr))
    boundary_p = perm_pvalue(boundary_auc, null_b, alternative="greater") if null_b else 1.0

    # --- Task B: Suffix Inventory Generalization (True Suffixes vs Non-Suffix Endings) ---
    blind_endings = collections.Counter()
    for w in unique_blind:
        signs = split_into_signs(w)
        for k in range(1, min(4, len(signs) - 1) + 1):
            blind_endings["".join(signs[-k:])] += 1

    cand_endings = [e for e, c in blind_endings.items() if c >= 3]
    y_true_s = [1 if e in gold_suffix_set else 0 for e in cand_endings]
    y_score_s = [suf_scores.get(e, 0.0) for e in cand_endings]
    suffix_auc = roc_auc_score(y_true_s, y_score_s) if (sum(y_true_s) > 0 and sum(y_true_s) < len(y_true_s)) else 0.5
    null_s = []
    if sum(y_true_s) > 0:
        yt_arr = np.array(y_true_s)
        ys_arr = np.array(y_score_s)
        for _ in range(n_perm):
            null_s.append(roc_auc_score(rng.permutation(yt_arr), ys_arr))
    suffix_p = perm_pvalue(suffix_auc, null_s, alternative="greater") if null_s else 1.0

    # Sample blind segmentations
    sample_segs = [segment_word_unsupervised(w, model) for w in unique_blind[:15]]
    n_segmented = sum(1 for w in unique_blind if segment_word_unsupervised(w, model)["suffix_chain"])

    return {
        "split": split_name,
        "n_unique_blind_words_len3plus": len(unique_blind),
        "fraction_segmented": round(n_segmented / max(1, len(unique_blind)), 4),
        "boundary_detection": {
            "n_gold_decomposable_words": matched_words,
            "n_candidate_boundaries": len(y_true_b),
            "n_true_boundaries": int(sum(y_true_b)),
            "roc_auc": round(boundary_auc, 4),
            "perm_p_value": round(boundary_p, 6),
            "null_mean_auc": round(float(np.mean(null_b)), 4) if null_b else 0.5,
        },
        "suffix_inventory_separation": {
            "n_recurring_blind_endings": len(cand_endings),
            "n_gold_suffixes_present": int(sum(y_true_s)),
            "roc_auc": round(suffix_auc, 4),
            "perm_p_value": round(suffix_p, 6),
            "null_mean_auc": round(float(np.mean(null_s)), 4) if null_s else 0.5,
        },
        "sample_segmentations": sample_segs[:10],
    }


def main() -> None:
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    lexicon = json.loads((PROCESSED_DIR / "meroitic_known_lexicon.json").read_text(encoding="utf-8"))
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))

    by_id = {ins["id"]: ins for ins in corpus["inscriptions"]}
    train_tokens = [t for i in splits["explore_train"] for t in by_id[i]["clean_tokens"]]
    blind_fun_tokens = [t for i in splits["blind_test_funerary"] for t in by_id[i]["clean_tokens"]]
    blind_roy_tokens = [t for i in splits["blind_test_royal"] for t in by_id[i]["clean_tokens"]]

    # Build gold evaluation sets (NEVER used during model fitting!)
    gold_suffix_set: Set[str] = set()
    for m in lexicon["morphemes"]:
        if m["position"] in ("suffix", "infix"):
            gold_suffix_set.add(m["canonical"])
            gold_suffix_set.update(m["variants"])
    # Add canonical composite Meroitic suffix chains attested in Rilly & de Voogt (2012):
    # determiner + copula/genitive/locative/plural: -l, -li, -le, -leb, -se, -s, -te, -ke, -lowi, -wi, -kwi, -b, -bhe, -bxe, -o, -i, -yi, -lse, -lte, -lke, -liwi, -sewi, -selo, -lo
    gold_suffix_set.update({
        "l", "li", "le", "lo", "leb", "lb", "b", "se", "s", "te", "yte", "ke", "kete",
        "i", "yi", "o", "wi", "lowi", "liwi", "kwi", "he", "xe", "bhe", "bxe",
        "lse", "lte", "lke", "selo", "sewi", "to", "w", "ne",
    })

    gold_root_set: Set[str] = set()
    for e in lexicon["lexical_entries"]:
        gold_root_set.add(e["canonical"])
        gold_root_set.update(e["variants"])

    # 1. Fit STRICTLY on explore_train
    model = fit_unsupervised_morphology(train_tokens)

    # Annotate top induced suffixes with whether they match Rilly/Griffith gold inventory (post-hoc audit ONLY)
    for item in model["top_induced_suffixes"]:
        item["in_gold_morphology"] = item["suffix"] in gold_suffix_set

    top20_precision = sum(1 for x in model["top_induced_suffixes"][:20] if x["in_gold_morphology"]) / 20.0
    top10_precision = sum(1 for x in model["top_induced_suffixes"][:10] if x["in_gold_morphology"]) / 10.0

    # 2. Blind evaluation on blind_test_funerary and blind_test_royal
    rng = np.random.default_rng(SEED)
    eval_fun = evaluate_blind_split("blind_test_funerary", blind_fun_tokens, model, gold_suffix_set, gold_root_set, rng, n_perm=1000)
    eval_roy = evaluate_blind_split("blind_test_royal", blind_roy_tokens, model, gold_suffix_set, gold_root_set, rng, n_perm=1000)

    # Apply BH-FDR across the 4 blind hypothesis tests
    raw_ps = [
        eval_fun["boundary_detection"]["perm_p_value"],
        eval_fun["suffix_inventory_separation"]["perm_p_value"],
        eval_roy["boundary_detection"]["perm_p_value"],
        eval_roy["suffix_inventory_separation"]["perm_p_value"],
    ]
    q_vals = bh_fdr(raw_ps)
    eval_fun["boundary_detection"]["bh_q_value"] = round(q_vals[0], 6)
    eval_fun["suffix_inventory_separation"]["bh_q_value"] = round(q_vals[1], 6)
    eval_roy["boundary_detection"]["bh_q_value"] = round(q_vals[2], 6)
    eval_roy["suffix_inventory_separation"]["bh_q_value"] = round(q_vals[3], 6)

    # Save learned morphology artifact for downstream exp05 & exp06 (trained ONLY on explore_train!)
    morph_artifact = {
        "trained_on": "explore_train_only",
        "seed": SEED,
        "top_induced_suffixes": model["top_induced_suffixes"],
        "all_suffix_scores": model["all_suffix_scores"],
        "rbe_map": model["rbe_map"],
        "lbe_map": model["lbe_map"],
    }
    (PROCESSED_DIR / "exp01_morphology_model.json").write_text(
        json.dumps(morph_artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metrics = {
        "experiment": "exp01_morphology_and_suffix_segmentation",
        "seed": SEED,
        "trained_strictly_on": "explore_train",
        "n_train_tokens": model["n_train_tokens"],
        "n_train_types": model["n_train_types"],
        "top10_gold_suffix_precision": round(top10_precision, 4),
        "top20_gold_suffix_precision": round(top20_precision, 4),
        "top20_induced_suffixes": model["top_induced_suffixes"][:20],
        "blind_eval_funerary": eval_fun,
        "blind_eval_royal": eval_roy,
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    notes = f"""# EXP01 — Unsupervised Agglutinative Morphology & Suffix Segmentation

- **Zero-leakage training:** Left/Right branching entropy and suffix-stem PPMI fitted **exclusively** on `explore_train` ({model['n_train_tokens']:,} tokens, {model['n_train_types']:,} types).
- **Unsupervised suffix discovery (post-hoc audit against Rilly & de Voogt 2012):**
  - Top-10 induced suffix precision: **{100*top10_precision:.1f}%**
  - Top-20 induced suffix precision: **{100*top20_precision:.1f}%**
  - Top induced suffixes: {", ".join(f"`-{x['suffix']}`" for x in model['top_induced_suffixes'][:12])}
- **Blind Test — Funerary Cemeteries (`blind_test_funerary`, unseen Faras/Shablul):**
  - Internal stem|suffix boundary ROC-AUC = **{eval_fun['boundary_detection']['roc_auc']:.4f}** (perm p = {eval_fun['boundary_detection']['perm_p_value']:.4f}, BH q = {eval_fun['boundary_detection']['bh_q_value']:.4f})
  - Grammatical suffix vs non-suffix ending ROC-AUC = **{eval_fun['suffix_inventory_separation']['roc_auc']:.4f}** (perm p = {eval_fun['suffix_inventory_separation']['perm_p_value']:.4f}, BH q = {eval_fun['suffix_inventory_separation']['bh_q_value']:.4f})
- **Blind Test — Royal Stelae (`blind_test_royal`, incl. REM 1003, REM 1044, REM 0094):**
  - Internal stem|suffix boundary ROC-AUC = **{eval_roy['boundary_detection']['roc_auc']:.4f}** (perm p = {eval_roy['boundary_detection']['perm_p_value']:.4f}, BH q = {eval_roy['boundary_detection']['bh_q_value']:.4f})
  - Grammatical suffix vs non-suffix ending ROC-AUC = **{eval_roy['suffix_inventory_separation']['roc_auc']:.4f}** (perm p = {eval_roy['suffix_inventory_separation']['perm_p_value']:.4f}, BH q = {eval_roy['suffix_inventory_separation']['bh_q_value']:.4f})
"""
    (EXP_DIR / "notes.md").write_text(notes, encoding="utf-8")
    print("EXP01 Top 12 induced suffixes:", [(x["suffix"], x["productivity_score"], x["in_gold_morphology"]) for x in model["top_induced_suffixes"][:12]])
    print("EXP01 Blind Funerary:", eval_fun["boundary_detection"], "|", eval_fun["suffix_inventory_separation"])
    print("EXP01 Blind Royal:", eval_roy["boundary_detection"], "|", eval_roy["suffix_inventory_separation"])


if __name__ == "__main__":
    main()
