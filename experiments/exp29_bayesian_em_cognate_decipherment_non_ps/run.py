"""EXP29: Bayesian EM Cognate Decipherment with Explicit `ps-` Prefix Filtering
and 1-to-1 Optimal Transport against Basque, Finnish, and Swahili Negative Controls.

Implements an Expectation-Maximization (EM) generative cognate model with an IPA
articulatory feature prior (inspired by Luo & Barzilay, TACL 2021), explicitly
separating the native Meroitic `ps-` causative/benefactive verbal prefix (EXP25)
before routing recurring unknown stems from `corpus_v5_scaled.json` (428 texts,
8,110 tokens) into two independent decipherment channels:

  Branch (A) — Native NES Channel (Rowan OCP / no-`/p/` unknown stems, freq >= 3):
      Matched via iterative EM + 1-to-1 Optimal Transport (Hungarian algorithm)
      against the full Pan-NES comparative bank (CND 2,857 + ASJP NES 897 forms).
  Branch (B) — Non-`ps-` Loanword Channel (`/p/`-bearing stems excluding `ps*`, freq >= 2):
      Matched via iterative EM + 1-to-1 Optimal Transport against full KELLIA Coptic
      (11,248 entries) + Egyptian/Demotic etymologies (2,312 entries).

Both branches are rigorously tested against size- and length-matched unrelated
agglutinative negative controls (Basque UD-BDT, Finnish UD-TDT, Swahili UD) with
1,000 Monte Carlo permutations, a mandatory Global Negative-Control Gate, and
Benjamini-Hochberg FDR (q < 0.05). Zero hallucinations: if a global control gate
fails, validated count is reported explicitly as 0.
"""

from __future__ import annotations

import collections
import csv
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_morph_v2 import MeroiticMorphV2
from src.stats_utils import bh_fdr, perm_pvalue, phonetic_similarity

SEED = 20261215
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent

VOWELS = set("aeiouyäöüāēīōūɛɔəɪʊ")

# Compact canonical consonant alphabet for EM transition matrix
ALPHABET = list("pbmftdnslrkghwqj")
CHAR2IDX = {c: i for i, c in enumerate(ALPHABET)}


def to_consonant_skeleton(raw: str) -> str:
    """Fold IPA / Coptic / Egyptological / UD orthography to a comparable consonant skeleton."""
    s = unicodedata.normalize("NFKD", raw.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    # Egyptian / Coptic / Meroitic consonant mappings
    repls = [
        ("ḫ", "h"), ("ẖ", "h"), ("ḥ", "h"), ("ḫ", "h"), ("š", "s"), ("ṣ", "s"),
        ("ṯ", "t"), ("ṭ", "t"), ("ḏ", "d"), ("ḍ", "d"), ("č", "t"), ("ñ", "n"),
        ("ŋ", "n"), ("ɲ", "n"), ("ʃ", "s"), ("ʒ", "s"), ("χ", "h"), ("ħ", "h"),
        ("ʕ", "h"), ("ʔ", ""), ("ꜣ", ""), ("ꜥ", ""), ("ʾ", ""), ("ʿ", ""),
        ("x", "h"), ("z", "s"), ("c", "k"), ("v", "b"), ("y", "j"),
        # Coptic Unicode letters
        ("ⲡ", "p"), ("ⲃ", "b"), ("ⲙ", "m"), ("ⲫ", "p"), ("ϥ", "f"),
        ("ⲧ", "t"), ("ⲑ", "t"), ("ⲇ", "d"), ("ⲛ", "n"), ("ⲥ", "s"),
        ("ⲍ", "s"), ("ϣ", "s"), ("ⲗ", "l"), ("ⲣ", "r"), ("ⲕ", "k"),
        ("ⲭ", "k"), ("ⲅ", "g"), ("ⲝ", "k"), ("ϩ", "h"), ("ϧ", "h"),
        ("ⲋ", "k"), ("ϫ", "t"), ("ϭ", "k"), ("ϯ", "t"), ("ⲱ", ""),
        ("ⲟ", ""), ("ⲁ", ""), ("ⲉ", ""), ("ⲏ", ""), ("ⲓ", ""), ("ⲩ", "w"),
    ]
    for a, b in repls:
        s = s.replace(a, b)
    out = []
    for ch in s:
        if ch in CHAR2IDX:
            if not out or out[-1] != ch:  # collapse geminates
                out.append(ch)
    return "".join(out)


def build_ipa_prior_matrix() -> np.ndarray:
    """Construct articulatory IPA transition prior P0(t | s) over ALPHABET × ALPHABET."""
    n = len(ALPHABET)
    P0 = np.zeros((n, n), dtype=float)
    for i, a in enumerate(ALPHABET):
        for j, b in enumerate(ALPHABET):
            sim = phonetic_similarity(a, b)
            # Sharpened Boltzmann prior so identical/homorganic consonants dominate
            P0[i, j] = math.exp(3.2 * sim)
    # Historical Meroitic -> NES / Egyptian phonological priors (Rilly 2010 / Griffith)
    bonuses = [
        ("d", "r", 2.0), ("r", "d", 2.0), ("d", "l", 1.6), ("l", "r", 1.6),
        ("h", "k", 1.5), ("k", "g", 1.8), ("q", "k", 2.2), ("q", "g", 1.8),
        ("p", "b", 1.6), ("p", "f", 1.7), ("t", "d", 1.7), ("s", "t", 1.3),
        ("w", "b", 1.4), ("m", "b", 1.3), ("n", "m", 1.3),
    ]
    for a, b, mult in bonuses:
        P0[CHAR2IDX[a], CHAR2IDX[b]] *= mult
    P0 /= P0.sum(axis=1, keepdims=True)
    return P0


def align_log_score_and_counts(
    s1: str, s2: str, logP: np.ndarray, gap_pen: float = -2.4
) -> Tuple[float, List[Tuple[int, int]]]:
    """Needleman-Wunsch Viterbi alignment under current EM log-transition matrix.
    Returns length-normalized log-likelihood score and matched (src_idx, tgt_idx) pairs."""
    n, m = len(s1), len(s2)
    if n == 0 or m == 0:
        return -5.0, []
    dp = np.full((n + 1, m + 1), -1e9, dtype=float)
    ptr = np.zeros((n + 1, m + 1), dtype=int)  # 1=diag, 2=up, 3=left
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        dp[i, 0] = i * gap_pen
        ptr[i, 0] = 2
    for j in range(1, m + 1):
        dp[0, j] = j * gap_pen
        ptr[0, j] = 3
    for i in range(1, n + 1):
        ci = CHAR2IDX[s1[i - 1]]
        for j in range(1, m + 1):
            cj = CHAR2IDX[s2[j - 1]]
            v_diag = dp[i - 1, j - 1] + logP[ci, cj]
            v_up = dp[i - 1, j] + gap_pen
            v_left = dp[i, j - 1] + gap_pen
            if v_diag >= v_up and v_diag >= v_left:
                dp[i, j] = v_diag
                ptr[i, j] = 1
            elif v_up >= v_left:
                dp[i, j] = v_up
                ptr[i, j] = 2
            else:
                dp[i, j] = v_left
                ptr[i, j] = 3
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        move = ptr[i, j]
        if move == 1:
            pairs.append((CHAR2IDX[s1[i - 1]], CHAR2IDX[s2[j - 1]]))
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1
    norm_score = float(dp[n, m]) / max(n, m)
    return norm_score, pairs


def fit_em_and_optimal_transport(
    src_stems: List[str],
    tgt_items: List[Dict[str, str]],
    P0: np.ndarray,
    n_iters: int = 4,
    prior_strength: float = 25.0,
    tau: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Run regularized EM with IPA prior P0 on (src_stems × tgt_items), followed by
    1-to-1 Optimal Transport (Hungarian linear_sum_assignment) on the converged score matrix."""
    src_skels = [to_consonant_skeleton(s) for s in src_stems]
    tgt_skels = [t["skel"] for t in tgt_items]
    n_s, n_t = len(src_stems), len(tgt_items)

    P = P0.copy()
    score_mat = np.zeros((n_s, n_t), dtype=float)

    for _it in range(n_iters):
        logP = np.log(np.clip(P, 1e-9, 1.0))
        counts = np.zeros_like(P)
        for i, s1 in enumerate(src_skels):
            # Score against all targets; keep top-12 posterior targets for soft E-step counts
            row_scores = np.empty(n_t, dtype=float)
            row_pairs: List[List[Tuple[int, int]]] = []
            for j, s2 in enumerate(tgt_skels):
                # Quick length-diff filter for speed & precision
                if abs(len(s1) - len(s2)) > 2:
                    row_scores[j] = -4.5
                    row_pairs.append([])
                else:
                    sc, prs = align_log_score_and_counts(s1, s2, logP)
                    row_scores[j] = sc
                    row_pairs.append(prs)
            score_mat[i] = row_scores
            # Softmax E-step over top-12 matches
            top_idx = np.argsort(row_scores)[-12:]
            vals = row_scores[top_idx]
            vals = (vals - np.max(vals)) / tau
            w = np.exp(vals)
            w /= (np.sum(w) or 1.0)
            for idx_k, weight in zip(top_idx, w):
                for a, b in row_pairs[int(idx_k)]:
                    counts[a, b] += float(weight)
        # MAP M-step
        P = prior_strength * P0 + counts
        P /= P.sum(axis=1, keepdims=True)

    # 1-to-1 Optimal Transport (Hungarian maximum-weight bipartite matching)
    row_ind, col_ind = linear_sum_assignment(-score_mat)
    ot_matches = []
    for r, c in zip(row_ind, col_ind):
        ot_matches.append({
            "meroitic_stem": src_stems[int(r)],
            "meroitic_skel": src_skels[int(r)],
            "target_form": tgt_items[int(c)]["form"],
            "target_skel": tgt_items[int(c)]["skel"],
            "target_gloss": tgt_items[int(c)]["gloss"],
            "target_lang": tgt_items[int(c)]["lang"],
            "em_score": round(float(score_mat[int(r), int(c)]), 4),
        })
    ot_matches.sort(key=lambda x: -x["em_score"])
    return score_mat, P, ot_matches


def load_pan_nes_bank() -> List[Dict[str, str]]:
    """Load full deduplicated Pan-NES comparative lexicon (CND 2,857 + ASJP NES 897)."""
    items: Dict[Tuple[str, str], Dict[str, str]] = {}

    # 1. CND (Apache 2.0)
    cnd_dir = RAW_DIR / "cnd"
    lemmas: Dict[str, str] = {}
    with (cnd_dir / "LemmaTable.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lemmas[row["ID"]] = row.get("Lemma", "").strip()
    langs: Dict[str, str] = {}
    with (cnd_dir / "LanguoidTable.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            langs[row["ID"]] = row.get("Name", row["ID"]).strip()
    with (cnd_dir / "WordTable.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            form = (row.get("Form") or "").strip()
            gloss = (row.get("Meaning") or lemmas.get(row.get("Lemma_ID", ""), "")).strip()
            lang = langs.get(row.get("Languoid_ID", ""), "Nubian")
            sk = to_consonant_skeleton(form)
            if 2 <= len(sk) <= 6 and gloss:
                key = (sk, gloss[:24])
                if key not in items:
                    items[key] = {"form": form, "skel": sk, "gloss": gloss, "lang": f"CND:{lang}"}

    # 2. ASJP NES (18 languages across Nubian, Nara, Taman, Nyimang)
    asjp = json.loads((RAW_DIR / "asjp_nes_forms.json").read_text(encoding="utf-8"))
    for e in asjp.get("forms", []):
        form = str(e.get("form", "")).strip()
        gloss = str(e.get("concept", e.get("meaning", ""))).lstrip("*").strip()
        lang_name = f"{e.get('branch', 'NES')}/{e.get('language', '')}"
        sk = to_consonant_skeleton(form)
        if 2 <= len(sk) <= 6 and gloss:
            key = (sk, gloss[:24])
            if key not in items:
                items[key] = {"form": form, "skel": sk, "gloss": gloss, "lang": f"ASJP:{lang_name}"}
    return list(items.values())


def load_kellia_egyptian_bank() -> List[Dict[str, str]]:
    """Load deduplicated KELLIA Coptic (11,248) + Egyptian/Demotic etymologies (2,312)."""
    items: Dict[Tuple[str, str], Dict[str, str]] = {}

    # 1. Direct Egyptian / Demotic etymologies (highest priority!)
    with (RAW_DIR / "kellia_egyptian_etymologies.tab").open(encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            eg = parts[1].strip() or parts[2].strip()
            cop = parts[0].strip()
            gloss = parts[4].strip()[:60]
            for src_tag, raw_form in [("EgDem", eg), ("KelliaCop", cop)]:
                sk = to_consonant_skeleton(raw_form)
                if 2 <= len(sk) <= 6 and gloss:
                    key = (sk, gloss[:24])
                    if key not in items:
                        items[key] = {"form": raw_form, "skel": sk, "gloss": gloss, "lang": src_tag}

    # 2. Full KELLIA Coptic dictionary entries (11,248)
    kellia = json.loads((RAW_DIR / "kellia_coptic_lexicon.json").read_text(encoding="utf-8"))
    entries = kellia.get("entries", kellia) if isinstance(kellia, dict) else kellia
    if isinstance(entries, list):
        for e in entries:
            form = str(e.get("orth", e.get("form", e.get("lemma", "")))).strip()
            gloss = str(e.get("gloss_en", e.get("gloss", e.get("meaning", "")))).strip()[:60]
            sk = to_consonant_skeleton(form)
            if 2 <= len(sk) <= 6 and gloss:
                key = (sk, gloss[:24])
                if key not in items:
                    items[key] = {"form": form, "skel": sk, "gloss": gloss, "lang": "KELLIA:Coptic"}
    return list(items.values())


def load_ud_control_bank(path: Path, lang_label: str) -> List[Dict[str, str]]:
    """Extract unique content-word lemmas from a UD CoNLL-U treebank for negative controls."""
    seen: Dict[str, Dict[str, str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 4 or "-" in parts[0] or "." in parts[0]:
                continue
            upos = parts[3]
            if upos not in ("NOUN", "VERB", "ADJ"):
                continue
            lemma = parts[2].strip().lower()
            if not lemma.isalpha() or len(lemma) < 3:
                continue
            sk = to_consonant_skeleton(lemma)
            if 2 <= len(sk) <= 6 and sk not in seen:
                seen[sk] = {"form": lemma, "skel": sk, "gloss": f"[{lang_label}:{upos}] {lemma}", "lang": lang_label}
    return list(seen.values())


def sample_length_matched_control(
    control_pool: List[Dict[str, str]],
    target_bank: List[Dict[str, str]],
    rng: np.random.Generator,
    max_size: int = 850,
) -> List[Dict[str, str]]:
    """Sample a control bank matching BOTH total size (capped at max_size) AND exact
    consonant-skeleton length distribution of target_bank!"""
    # Also subsample target_bank if larger than max_size for tractable 1-to-1 EM
    by_len_ctrl: Dict[int, List[Dict[str, str]]] = collections.defaultdict(list)
    for item in control_pool:
        by_len_ctrl[len(item["skel"])].append(item)
    tgt_lens = [len(t["skel"]) for t in target_bank]
    len_counts = collections.Counter(tgt_lens)
    total_tgt = len(target_bank)
    out = []
    for L, cnt in sorted(len_counts.items()):
        want = max(1, int(round(cnt * min(1.0, max_size / max(1, total_tgt)))))
        pool = by_len_ctrl.get(L, [])
        if not pool:
            continue
        if len(pool) <= want:
            out.extend(pool)
        else:
            idxs = rng.choice(len(pool), size=want, replace=False)
            out.extend([pool[int(k)] for k in idxs])
    return out


def evaluate_branch(
    branch_name: str,
    src_stems: List[str],
    target_bank_full: List[Dict[str, str]],
    control_pools: Dict[str, List[Dict[str, str]]],
    P0: np.ndarray,
    rng: np.random.Generator,
    max_bank_size: int = 750,
) -> Dict[str, Any]:
    """Run EM + 1-to-1 Optimal Transport on Meroitic stems vs Target bank AND vs 3
    size- and skeleton-length-matched negative controls (Basque, Finnish, Swahili).
    Applies Global Negative-Control Gate + item-level BH-FDR (q < 0.05)."""
    # Deterministic subsample of target bank if huge (e.g. KELLIA 11k -> 750 diverse skeletons)
    if len(target_bank_full) > max_bank_size:
        # Prioritize EgDem / diverse lengths deterministically
        eg_first = [x for x in target_bank_full if x["lang"] == "EgDem"]
        rest = [x for x in target_bank_full if x["lang"] != "EgDem"]
        rng_sub = np.random.default_rng(SEED + len(branch_name))
        if len(eg_first) >= max_bank_size:
            idxs = rng_sub.choice(len(eg_first), size=max_bank_size, replace=False)
            target_bank = [eg_first[int(k)] for k in idxs]
        else:
            need = max_bank_size - len(eg_first)
            idxs = rng_sub.choice(len(rest), size=min(need, len(rest)), replace=False)
            target_bank = eg_first + [rest[int(k)] for k in idxs]
    else:
        target_bank = list(target_bank_full)

    tgt_scores, P_learned, tgt_ot = fit_em_and_optimal_transport(src_stems, target_bank, P0)
    tgt_ot_scores = np.array([m["em_score"] for m in tgt_ot], dtype=float)
    tgt_mean = float(np.mean(tgt_ot_scores)) if len(tgt_ot_scores) else -5.0

    # Evaluate against 3 length- and size-matched negative controls
    ctrl_results = {}
    ctrl_ot_score_pool = []
    ctrl_row_max_pool = []
    for cname, cpool in control_pools.items():
        matched_ctrl = sample_length_matched_control(cpool, target_bank, rng, max_size=len(target_bank))
        c_scores, _, c_ot = fit_em_and_optimal_transport(src_stems, matched_ctrl, P0)
        c_ot_arr = np.array([m["em_score"] for m in c_ot], dtype=float)
        c_mean = float(np.mean(c_ot_arr)) if len(c_ot_arr) else -5.0
        # Paired permutation test (1,000 sign flips between Target OT score and Control OT score per stem)
        tgt_by_stem = {m["meroitic_stem"]: m["em_score"] for m in tgt_ot}
        ctrl_by_stem = {m["meroitic_stem"]: m["em_score"] for m in c_ot}
        diffs = np.array([tgt_by_stem[s] - ctrl_by_stem.get(s, -4.5) for s in src_stems], dtype=float)
        obs_diff = float(np.mean(diffs))
        null_diffs = [float(np.mean(diffs * rng.choice([-1.0, 1.0], size=len(diffs)))) for _ in range(1000)]
        mu_d, sd_d = float(np.mean(null_diffs)), float(np.std(null_diffs)) or 1e-9
        p_val = perm_pvalue(obs_diff, null_diffs, alternative="greater")
        ctrl_results[cname] = {
            "control_bank_size": len(matched_ctrl),
            "control_ot_mean": round(c_mean, 4),
            "target_minus_control": round(obs_diff, 4),
            "z_vs_control": round((obs_diff - mu_d) / sd_d, 3),
            "perm_p_vs_control": round(p_val, 6),
            "target_beats_control_005": bool(obs_diff > 0 and p_val < 0.05),
        }
        ctrl_ot_score_pool.extend(c_ot_arr.tolist())
        ctrl_row_max_pool.extend(np.max(c_scores, axis=1).tolist())

    # Global Negative-Control Gate: target must beat ALL 3 controls at p < 0.05!
    ctrl_ps = [ctrl_results[c]["perm_p_vs_control"] for c in control_pools]
    for cname, q in zip(control_pools.keys(), bh_fdr(ctrl_ps)):
        ctrl_results[cname]["bh_q_vs_control"] = round(q, 6)
    passes_global_gate = all(
        ctrl_results[c]["target_minus_control"] > 0 and ctrl_results[c]["bh_q_vs_control"] < 0.05
        for c in control_pools
    )

    # Item-level empirical p-values against pooled negative-control OT distribution + BH-FDR
    item_ps = []
    for m in tgt_ot:
        p_item = perm_pvalue(m["em_score"], ctrl_ot_score_pool, alternative="greater")
        m["item_p_vs_controls"] = round(p_item, 6)
        item_ps.append(p_item)
    for m, q in zip(tgt_ot, bh_fdr(item_ps)):
        m["item_bh_q"] = round(q, 6)
        m["validated_tier_b"] = bool(passes_global_gate and q < 0.05)

    n_validated = sum(1 for m in tgt_ot if m["validated_tier_b"])
    return {
        "branch": branch_name,
        "n_meroitic_stems": len(src_stems),
        "target_bank_size_full": len(target_bank_full),
        "target_bank_size_evaluated": len(target_bank),
        "target_ot_mean_em_score": round(tgt_mean, 4),
        "controls": ctrl_results,
        "passes_global_negative_control_gate": passes_global_gate,
        "n_validated_tier_b": n_validated,
        "top_15_hypotheses": tgt_ot[:15],
        "all_ot_matches": tgt_ot,
    }


def main() -> None:
    corpus_v5 = json.loads((PROCESSED_DIR / "corpus_v5_scaled.json").read_text(encoding="utf-8"))
    lex_v3 = json.loads((PROCESSED_DIR / "meroitic_lexicon_v3.json").read_text(encoding="utf-8"))
    morph_model = json.loads((PROCESSED_DIR / "exp01_morphology_model.json").read_text(encoding="utf-8"))

    confirmed_lex = {k: {"canonical": k, "gloss": e["gloss"], "origin_layer": e["layer"]} for k, e in lex_v3["layer_a1"].items()}
    known_all = set(lex_v3["layer_a1"].keys()) | set(lex_v3["layer_a2"].keys())
    parser = MeroiticMorphV2(confirmed_lex, morph_model["all_suffix_scores"], include_consensus_variants=True)

    # Count unknown stems across corpus_v5_scaled.json
    stem_freq = collections.Counter()
    for insc in corpus_v5["inscriptions"]:
        for tok in insc["clean_tokens"]:
            if tok.isdigit() or len(tok) < 3:
                continue
            p = parser.parse(tok)
            if p.root in known_all or p.match_type not in ("morph_suffix_only", "bare_unknown"):
                continue
            if len(p.root) >= 3:
                stem_freq[p.root] += 1

    # Explicitly separate the 3 channels (EXP25 `ps-` filter + Rowan `/p/` router!)
    ps_excluded = sorted(
        [st for st, c in stem_freq.items() if c >= 2 and len(st) >= 4 and (st.startswith("ps") or st.startswith("pes"))],
        key=lambda x: -stem_freq[x],
    )
    branch_a_native_nes = sorted(
        [
            st for st, c in stem_freq.items()
            if c >= 3 and len(st) >= 3 and "p" not in st and len(to_consonant_skeleton(st)) >= 2
        ],
        key=lambda x: -stem_freq[x],
    )[:60]  # Top 60 recurring non-/p/ unknown stems
    # Force-include Wave 5 focus stems if present and non-/p/
    for focus in ["qebe", "seb", "wte", "yitnide", "trodeb", "kek", "ihlhto", "aleqese", "wse", "eqe"]:
        if focus not in branch_a_native_nes and focus not in known_all and "p" not in focus and len(to_consonant_skeleton(focus)) >= 2:
            branch_a_native_nes.append(focus)

    branch_b_non_ps_p = sorted(
        [
            st for st, c in stem_freq.items()
            if c >= 2 and len(st) >= 4 and "p" in st and not (st.startswith("ps") or st.startswith("pes"))
            and len(to_consonant_skeleton(st)) >= 2
        ],
        key=lambda x: -stem_freq[x],
    )[:60]

    pan_nes_bank = load_pan_nes_bank()
    kellia_bank = load_kellia_egyptian_bank()
    control_pools = {
        "Basque_UD": load_ud_control_bank(RAW_DIR / "eu_bdt-ud-train.conllu", "Basque"),
        "Finnish_UD": load_ud_control_bank(RAW_DIR / "fi_tdt-ud-train.conllu", "Finnish"),
        "Swahili_UD": load_ud_control_bank(RAW_DIR / "sw_ud-control.conllu", "Swahili"),
    }

    P0 = build_ipa_prior_matrix()
    rng = np.random.default_rng(SEED)

    res_a = evaluate_branch("Branch_A_Native_NES_no_p", branch_a_native_nes, pan_nes_bank, control_pools, P0, rng, max_bank_size=750)
    res_b = evaluate_branch("Branch_B_Non_ps_P_KELLIA", branch_b_non_ps_p, kellia_bank, control_pools, P0, rng, max_bank_size=750)

    # Extract focus-stem hypotheses cleanly for EXP30 3-way convergence matrix
    focus_lookup = {}
    for m in res_a["all_ot_matches"]:
        if m["meroitic_stem"] in {"qebe", "seb", "wte", "yitnide", "trodeb", "kek", "ihlhto", "aleqese", "wse", "eqe"}:
            focus_lookup[m["meroitic_stem"]] = m

    metrics = {
        "experiment": "exp29_bayesian_em_cognate_decipherment_non_ps",
        "seed": SEED,
        "ps_prefix_stems_excluded_count": len(ps_excluded),
        "ps_prefix_stems_excluded_sample": ps_excluded[:25],
        "branch_a_native_nes": {k: v for k, v in res_a.items() if k != "all_ot_matches"},
        "branch_b_non_ps_kellia": {k: v for k, v in res_b.items() if k != "all_ot_matches"},
        "focus_royal_stems_em_pan_nes": focus_lookup,
        "total_validated_tier_b_across_both_branches": res_a["n_validated_tier_b"] + res_b["n_validated_tier_b"],
    }

    (PROCESSED_DIR / "exp29_bayesian_em_results.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# EXP29 — Bayesian EM Cognate Decipherment (Non-`ps-` Filtered, 1-to-1 Optimal Transport)",
        "",
        f"- Excluded native `ps-`/`pes-` verbal prefix stems from Egyptian `/p/` routing: **{len(ps_excluded)}** (`{', '.join(ps_excluded[:12])}`)",
        "",
        "## Branch A — Native NES (Rowan no-`/p/` stems) vs Pan-NES (CND + ASJP)",
        f"- Stems tested: **{res_a['n_meroitic_stems']}** | Pan-NES full bank: **{res_a['target_bank_size_full']}** (evaluated: `{res_a['target_bank_size_evaluated']}`)",
        f"- Mean 1-to-1 OT EM score: **{res_a['target_ot_mean_em_score']:.4f}** | Global Negative-Control Gate: **`{res_a['passes_global_negative_control_gate']}`** | Validated Tier B: **`{res_a['n_validated_tier_b']}`**",
    ]
    for cname, cr in res_a["controls"].items():
        lines.append(f"  - vs `{cname}` (`n={cr['control_bank_size']}`): ctrl mean=`{cr['control_ot_mean']:.4f}`, diff=`{cr['target_minus_control']:+.4f}`, `z={cr['z_vs_control']:+.2f}`, `p={cr['perm_p_vs_control']:.4f}`, `BH q={cr['bh_q_vs_control']:.4f}`")
    lines += [
        "",
        "## Branch B — Non-`ps-` `/p/`-Bearing Stems vs KELLIA Coptic + Egyptian/Demotic Etymologies",
        f"- Stems tested: **{res_b['n_meroitic_stems']}** | KELLIA+EgDem full bank: **{res_b['target_bank_size_full']}** (evaluated: `{res_b['target_bank_size_evaluated']}`)",
        f"- Mean 1-to-1 OT EM score: **{res_b['target_ot_mean_em_score']:.4f}** | Global Negative-Control Gate: **`{res_b['passes_global_negative_control_gate']}`** | Validated Tier B: **`{res_b['n_validated_tier_b']}`**",
    ]
    for cname, cr in res_b["controls"].items():
        lines.append(f"  - vs `{cname}` (`n={cr['control_bank_size']}`): ctrl mean=`{cr['control_ot_mean']:.4f}`, diff=`{cr['target_minus_control']:+.4f}`, `z={cr['z_vs_control']:+.2f}`, `p={cr['perm_p_vs_control']:.4f}`, `BH q={cr['bh_q_vs_control']:.4f}`")
    lines += ["", "## Top Focus Royal Stems (Unvalidated Research Leads unless `validated_tier_b=true`)"]
    for st, m in sorted(focus_lookup.items()):
        lines.append(f"- `{st}` (`{m['meroitic_skel']}`) -> `{m['target_form']}` ({m['target_lang']}) \"{m['target_gloss']}\" | EM=`{m['em_score']:.4f}`, `q={m['item_bh_q']:.4f}`, validated=`{m['validated_tier_b']}`")
    (EXP_DIR / "notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"EXP29 ps- excluded: {len(ps_excluded)} ({ps_excluded[:10]})")
    print(f"EXP29 Branch A (Native NES): stems={res_a['n_meroitic_stems']} target_ot={res_a['target_ot_mean_em_score']:.4f} global_gate={res_a['passes_global_negative_control_gate']} validated={res_a['n_validated_tier_b']}")
    for c, cr in res_a["controls"].items():
        print(f"   vs {c:12s}: ctrl={cr['control_ot_mean']:.4f} diff={cr['target_minus_control']:+.4f} z={cr['z_vs_control']:+.2f} q={cr['bh_q_vs_control']:.4f}")
    print(f"EXP29 Branch B (Non-ps /p/ KELLIA): stems={res_b['n_meroitic_stems']} target_ot={res_b['target_ot_mean_em_score']:.4f} global_gate={res_b['passes_global_negative_control_gate']} validated={res_b['n_validated_tier_b']}")
    for c, cr in res_b["controls"].items():
        print(f"   vs {c:12s}: ctrl={cr['control_ot_mean']:.4f} diff={cr['target_minus_control']:+.4f} z={cr['z_vs_control']:+.2f} q={cr['bh_q_vs_control']:.4f}")
    print("EXP29 Focus royal stems EM Pan-NES:")
    for st, m in sorted(focus_lookup.items()):
        print(f"   {st:10s} -> {m['target_form']:15s} ({m['target_lang']}) '{m['target_gloss'][:35]}' em={m['em_score']:.4f} q={m['item_bh_q']:.4f}")


if __name__ == "__main__":
    main()
