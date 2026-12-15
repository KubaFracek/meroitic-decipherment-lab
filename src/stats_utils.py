"""Statistical and phonological alignment utilities for meroitic-decipherment-lab.

Provides:
  - Benjamini-Hochberg FDR correction (`bh_fdr`)
  - Permutation p-value helper (`perm_pvalue`)
  - Pure-NumPy ROC-AUC (`roc_auc_score`)
  - Articulatory feature-weighted phonetic alignment (`phonetic_similarity`)
    supporting Meroitic, Old Nubian / Proto-NES, Egyptian / Demotic, Basque, and Finnish.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np


def bh_fdr(p_values: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg step-up FDR adjustment returning q-values in input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        p = float(indexed[rank_idx][1])
        q = min(running_min, p * m / rank)
        running_min = q
        q_sorted[rank_idx] = min(1.0, max(0.0, q))
    q_out = [0.0] * m
    for rank_idx, (orig_idx, _) in enumerate(indexed):
        q_out[orig_idx] = q_sorted[rank_idx]
    return q_out


def perm_pvalue(observed: float, null_samples: Sequence[float], alternative: str = "greater") -> float:
    """Exact Monte Carlo permutation p-value with +1 smoothing: (k + 1) / (N + 1)."""
    arr = np.asarray(null_samples, dtype=float)
    n = len(arr)
    if n == 0:
        return 1.0
    if alternative == "greater":
        k = int(np.sum(arr >= observed))
    elif alternative == "less":
        k = int(np.sum(arr <= observed))
    else:
        mean = float(np.mean(arr))
        k = int(np.sum(np.abs(arr - mean) >= abs(observed - mean)))
    return float((k + 1) / (n + 1))


def roc_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC with average-rank tie handling (pure NumPy)."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys)
    ys_sorted = ys[order]
    yt_sorted = yt[order]
    ranks = np.empty(len(ys), dtype=float)
    i = 0
    while i < len(ys):
        j = i
        while j + 1 < len(ys) and ys_sorted[j + 1] == ys_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[yt_sorted == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


# Articulatory feature vectors:
# (consonantal, labial, coronal, dorsal, nasal, liquid, fricative, voiced, rounded)
_PHONEME_FEATURES: Dict[str, Tuple[float, ...]] = {
    # Stops
    "p": (1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "b": (1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    "t": (1, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "d": (1, 0.0, 1.0, 0.0, 0.0, 0.2, 0.0, 1.0, 0.0),  # Meroitic d = /d~ɽ/
    "k": (1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "g": (1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    "q": (1, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0),  # /kʷ/
    # Fricatives / Affricates
    "f": (1, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "v": (1, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
    "s": (1, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "z": (1, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
    "c": (1, 0.0, 0.8, 0.2, 0.0, 0.0, 0.7, 0.0, 0.0),
    "j": (1, 0.0, 0.7, 0.3, 0.0, 0.0, 0.5, 1.0, 0.0),
    "x": (1, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0),  # /χ/
    "h": (1, 0.2, 0.0, 0.9, 0.0, 0.0, 1.0, 0.0, 0.7),  # Meroitic ẖ /χʷ/ or glottal /h/
    # Nasals
    "m": (1, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0),
    "n": (1, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0),
    "ŋ": (1, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0),
    # Liquids & Glides
    "r": (1, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
    "l": (1, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
    "w": (0.5, 0.9, 0.0, 0.4, 0.0, 0.3, 0.0, 1.0, 1.0),
    "y": (0.5, 0.0, 0.5, 0.6, 0.0, 0.3, 0.0, 1.0, 0.0),
    # Vowels
    "a": (0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0, 0.0),
    "e": (0, 0.0, 0.4, 0.2, 0.0, 0.0, 0.0, 1.0, 0.0),
    "i": (0, 0.0, 0.6, 0.3, 0.0, 0.0, 0.0, 1.0, 0.0),
    "o": (0, 0.4, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0),
    "u": (0, 0.5, 0.0, 0.6, 0.0, 0.0, 0.0, 1.0, 1.0),
}

_NORMALIZE_IPA_MAP = [
    ("sh", "s"), ("š", "s"), ("ś", "s"), ("ṣ", "s"), ("ç", "s"), ("č", "c"), ("tʃ", "c"), ("tx", "c"), ("ts", "s"), ("tz", "s"),
    ("kh", "x"), ("ḫ", "x"), ("ẖ", "h"), ("ḥ", "h"), ("ħ", "h"), ("χ", "x"), ("ɣ", "g"), ("ʕ", "a"), ("ʔ", "a"),
    ("ng", "ŋ"), ("ɲ", "n"), ("ñ", "n"), ("ṅ", "n"), ("ŋ", "ŋ"),
    ("dj", "j"), ("dʒ", "j"), ("ɟ", "j"), ("δ", "d"), ("ð", "d"), ("θ", "t"), ("ṭ", "t"), ("ḍ", "d"), ("ɽ", "r"), ("ɾ", "r"),
    ("kw", "q"), ("kʷ", "q"), ("gw", "q"), ("gʷ", "q"), ("w", "w"),
    ("ä", "a"), ("ā", "a"), ("á", "a"), ("à", "a"), ("â", "a"), ("ɛ", "e"), ("ē", "e"), ("é", "e"), ("è", "e"), ("ə", "e"), ("ë", "e"),
    ("ī", "i"), ("í", "i"), ("ì", "i"), ("î", "i"), ("ɨ", "i"), ("ɪ", "i"),
    ("ō", "o"), ("ó", "o"), ("ò", "o"), ("ô", "o"), ("ö", "o"), ("ɔ", "o"),
    ("ū", "u"), ("ú", "u"), ("ù", "u"), ("û", "u"), ("ü", "u"), ("ʊ", "u"),
]


def to_phoneme_seq(word: str, consonant_skeleton: bool = False) -> str:
    """Normalize any comparative form (Meroitic, Old Nubian, Proto-NES, Basque, Finnish, Egyptian) to phonemes."""
    s = word.lower().strip()
    s = re.sub(r"[\*\-\(\)\[\]\?\.\d\s,/';:~]", "", s)
    for src, dst in _NORMALIZE_IPA_MAP:
        s = s.replace(src, dst)
    # Collapse geminates for cross-orthography robustness (e.g. Old Nubian kk, Finnish tt)
    out = []
    for ch in s:
        if ch in _PHONEME_FEATURES:
            if consonant_skeleton and ch in "aeiou":
                continue
            if not out or out[-1] != ch:
                out.append(ch)
    return "".join(out)


def _char_sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    va = _PHONEME_FEATURES.get(a)
    vb = _PHONEME_FEATURES.get(b)
    if va is None or vb is None:
        return 1.0
    dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(va, vb)))
    # Normalize roughly into [0, 1.2]
    return min(1.2, dist / 2.0)


def phonetic_similarity(
    word_a: str,
    word_b: str,
    *,
    consonant_weight: float = 0.65,
    custom_bonus: Dict[Tuple[str, str], float] | None = None,
) -> float:
    """Feature-weighted Needleman-Wunsch phonological similarity in [0, 1].

    Combines full-phoneme alignment (weight 1 - consonant_weight) with
    consonant-skeleton alignment (weight consonant_weight), because Meroitic
    alphasyllabic orthography leaves inherent /a/ unmarked and omits preconsonantal nasals.
    """
    pa = to_phoneme_seq(word_a, consonant_skeleton=False)
    pb = to_phoneme_seq(word_b, consonant_skeleton=False)
    if not pa or not pb:
        return 0.0

    def _nw_sim(sa: str, sb: str) -> float:
        m, n = len(sa), len(sb)
        if m == 0 or n == 0:
            return 0.0
        dp = np.zeros((m + 1, n + 1), dtype=float)
        gap = 0.85
        for i in range(1, m + 1):
            dp[i, 0] = i * gap
        for j in range(1, n + 1):
            dp[0, j] = j * gap
        for i in range(1, m + 1):
            ca = sa[i - 1]
            for j in range(1, n + 1):
                cb = sb[j - 1]
                sub = _char_sub_cost(ca, cb)
                if custom_bonus and (ca, cb) in custom_bonus:
                    sub = max(0.0, sub - custom_bonus[(ca, cb)])
                dp[i, j] = min(
                    dp[i - 1, j - 1] + sub,
                    dp[i - 1, j] + gap,
                    dp[i, j - 1] + gap,
                )
        max_len = max(m, n)
        return float(max(0.0, 1.0 - dp[m, n] / (max_len * gap)))

    full_sim = _nw_sim(pa, pb)
    ca = to_phoneme_seq(word_a, consonant_skeleton=True)
    cb = to_phoneme_seq(word_b, consonant_skeleton=True)
    cons_sim = _nw_sim(ca, cb) if (ca and cb) else full_sim
    return float((1.0 - consonant_weight) * full_sim + consonant_weight * cons_sim)
