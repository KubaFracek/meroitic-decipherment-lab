"""Proto-Northern East Sudanic (Rilly 2010) Sound-Law & Meroitic Orthographic-Expansion Transducer.

Models two strictly documented Meroitic writing-system properties plus Rilly's (2010)
regular Proto-NES consonant correspondences:
  1. Inherent `/a/` expansion: bare Meroitic consonant signs `C` not followed by `e/i/o`
     carry an inherent vowel `/a/` (e.g., `kdi` -> `kadi`, `abr` -> `abar`, `mlo` -> `malo`).
  2. Preconsonantal nasal invisibility: Meroitic orthography omits nasals (`n, m, ŋ`)
     before obstruents (e.g., `ktke` = /kandake/, `ant` = /amntr/). When aligning a
     Meroitic form against ANY target language (NES or negative control), deleting a
     preconsonantal nasal in the target incurs a reduced gap penalty (0.15 vs 0.85).
  3. Rilly (2010) Proto-NES sound-law cost table (applied identically to NES AND
     Basque/Finnish/Swahili controls to guarantee zero confirmation bias!).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from src.meroitic_script import split_into_signs
from src.stats_utils import _char_sub_cost, to_phoneme_seq

VOWELS = set("aeiou")
NASALS = set("nmŋ")
OBSTRUENTS = set("pbtdkgqfvsxzhcj")

# Regular Proto-NES <-> Meroitic correspondence substitution costs (Rilly 2010; Rilly & de Voogt 2012)
# Lower cost = attested regular historical reflex between Meroitic and Nubian/Nara/Taman/Nyima.
PROTO_NES_SOUND_LAWS: Dict[Tuple[str, str], float] = {
    # Labiovelar *gʷ/*kʷ > Meroitic b/q/w vs Nubian g/k/w/u (e.g. *gu pl -> Mero. -b- vs ONW -gou)
    ("b", "g"): 0.22, ("b", "k"): 0.30, ("b", "w"): 0.20, ("b", "p"): 0.15, ("b", "f"): 0.22, ("b", "m"): 0.32,
    ("p", "b"): 0.15, ("p", "f"): 0.18, ("p", "w"): 0.28,
    ("q", "k"): 0.10, ("q", "g"): 0.15, ("q", "w"): 0.28,
    ("k", "g"): 0.12, ("k", "q"): 0.10, ("k", "x"): 0.25, ("k", "h"): 0.30,
    # Coronal *d > Meroitic d (/ɽ/) / l vs Nubian d / r / l / t (e.g. *kadi > kdi ~ kiri; *de > -l ~ -d/-t)
    ("d", "r"): 0.18, ("d", "l"): 0.20, ("d", "t"): 0.15, ("d", "j"): 0.25,
    ("l", "d"): 0.20, ("l", "r"): 0.16, ("l", "t"): 0.26, ("l", "n"): 0.30,
    ("r", "d"): 0.18, ("r", "l"): 0.16, ("r", "t"): 0.32,
    # Sibilant / dental *s / *st > Meroitic s / t vs Nubian s / t / c (e.g. *ast water > ato ~ essi/es)
    ("t", "s"): 0.22, ("t", "d"): 0.15, ("t", "c"): 0.25,
    ("s", "t"): 0.22, ("s", "c"): 0.18, ("s", "z"): 0.14, ("s", "j"): 0.24,
    # Velar / uvular fricatives ḫ (/χ/), ẖ (/χʷ/) vs Nubian k / g / h / w / ∅
    ("x", "k"): 0.22, ("x", "g"): 0.24, ("x", "h"): 0.15,
    ("h", "k"): 0.25, ("h", "g"): 0.25, ("h", "w"): 0.25, ("h", "x"): 0.15,
    # Nasals & velar nasal *ŋ
    ("n", "ŋ"): 0.14, ("n", "m"): 0.22, ("m", "n"): 0.22,
    # Glides & vowels (Meroitic o = /u~o/, e = /e~ə~∅/)
    ("o", "u"): 0.08, ("u", "o"): 0.08, ("e", "i"): 0.14, ("i", "e"): 0.14,
    ("e", "a"): 0.18, ("a", "e"): 0.18, ("a", "o"): 0.22, ("o", "a"): 0.22,
    ("w", "u"): 0.14, ("w", "o"): 0.18, ("y", "i"): 0.12, ("y", "e"): 0.18,
}


def expand_meroitic_orthography(canonical_mero: str) -> str:
    """Expand Meroitic alphasyllabic spelling by inserting inherent `/a/` after bare C(a) signs.

    Follows Rilly & de Voogt (2012):
      - `a, e, i, o` are vocalic modifiers (`e` is also zero-vowel killer).
      - `ne, se, te, to` already carry explicit vowels/schwa.
      - Any other consonant sign NOT followed by `e/i/o` (and not final `l/r/s/n/m/k/d` killer)
        is realized with inherent `/a/` (e.g., `kdi` -> `kadi`, `mlo` -> `malo`, `abr` -> `abar`,
        `lh` -> `laha`, `mk` -> `maka`, `ked` -> `keda`, `tk` -> `taka`).
    """
    signs = split_into_signs(canonical_mero)
    out = []
    n = len(signs)
    for i, s in enumerate(signs):
        if s in ("a", "e", "i", "o"):
            out.append(s)
        elif s in ("ne", "se", "te", "to"):
            out.append(s)
        else:
            out.append(s)
            nxt = signs[i + 1] if i + 1 < n else ""
            # Insert inherent /a/ if not followed by explicit vowel sign
            if nxt not in ("e", "i", "o", "a"):
                # Don't add trailing /a/ on final single coda consonant of a 3+ sign word
                if i < n - 1 or n <= 2:
                    out.append("a")
    return to_phoneme_seq("".join(out), consonant_skeleton=False)


def transduced_similarity(
    mero_canonical: str,
    target_word: str,
    *,
    mode: str = "full_sound_laws",
    consonant_weight: float = 0.55,
) -> float:
    """Compute Meroitic -> target phonological similarity under three ablation modes:
      - `raw`: baseline Wave 1 feature alignment (no inherent-/a/, no nasal invisibility, no sound laws)
      - `ortho_only`: inherent-/a/ expansion + preconsonantal nasal invisibility ONLY (family-agnostic)
      - `full_sound_laws`: ortho_only + Rilly (2010) Proto-NES regular sound-law cost table
    """
    if mode == "raw":
        ma = to_phoneme_seq(mero_canonical, consonant_skeleton=False)
        ca = to_phoneme_seq(mero_canonical, consonant_skeleton=True)
    else:
        ma = expand_meroitic_orthography(mero_canonical)
        ca = to_phoneme_seq(mero_canonical, consonant_skeleton=True)

    tb = to_phoneme_seq(target_word, consonant_skeleton=False)
    cb = to_phoneme_seq(target_word, consonant_skeleton=True)
    if not ma or not tb:
        return 0.0

    use_nasal_rule = mode in ("ortho_only", "full_sound_laws")
    use_sound_laws = mode == "full_sound_laws"

    def _align(sa: str, sb: str, is_cons: bool) -> float:
        m, n = len(sa), len(sb)
        if m == 0 or n == 0:
            return 0.0
        dp = np.zeros((m + 1, n + 1), dtype=float)
        base_gap = 0.85

        for i in range(1, m + 1):
            # Meroitic final/epenthetic schwa 'e' or inherent 'a' deletion is softer
            g_a = 0.45 if (not is_cons and sa[i - 1] in ("e", "a") and use_nasal_rule) else base_gap
            dp[i, 0] = dp[i - 1, 0] + g_a

        for j in range(1, n + 1):
            ch_b = sb[j - 1]
            nxt_b = sb[j] if j < n else ""
            # Preconsonantal nasal invisibility in target language (e.g., kandake -> ktke)
            if use_nasal_rule and ch_b in NASALS and nxt_b in OBSTRUENTS:
                g_b = 0.15
            elif use_nasal_rule and (not is_cons) and ch_b in VOWELS:
                g_b = 0.50
            else:
                g_b = base_gap
            dp[0, j] = dp[0, j - 1] + g_b

        for i in range(1, m + 1):
            ca_i = sa[i - 1]
            g_a = 0.45 if (not is_cons and ca_i in ("e", "a") and use_nasal_rule) else base_gap
            for j in range(1, n + 1):
                cb_j = sb[j - 1]
                nxt_b = sb[j] if j < n else ""
                if use_nasal_rule and cb_j in NASALS and nxt_b in OBSTRUENTS:
                    g_b = 0.15
                elif use_nasal_rule and (not is_cons) and cb_j in VOWELS:
                    g_b = 0.50
                else:
                    g_b = base_gap

                if ca_i == cb_j:
                    sub = 0.0
                elif use_sound_laws and (ca_i, cb_j) in PROTO_NES_SOUND_LAWS:
                    sub = PROTO_NES_SOUND_LAWS[(ca_i, cb_j)]
                else:
                    sub = _char_sub_cost(ca_i, cb_j)

                dp[i, j] = min(
                    dp[i - 1, j - 1] + sub,
                    dp[i - 1, j] + g_a,
                    dp[i, j - 1] + g_b,
                )

        # Effective normalizer accounts for silent preconsonantal nasals not inflating denominator
        eff_n = n
        if use_nasal_rule:
            silent_n = sum(1 for k in range(n - 1) if sb[k] in NASALS and sb[k + 1] in OBSTRUENTS)
            eff_n = max(1, n - 0.5 * silent_n)
        norm = max(m, eff_n) * base_gap
        return float(max(0.0, 1.0 - dp[m, n] / norm))

    full_s = _align(ma, tb, is_cons=False)
    cons_s = _align(ca, cb, is_cons=True) if (ca and cb) else full_s
    return float((1.0 - consonant_weight) * full_s + consonant_weight * cons_s)
