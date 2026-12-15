"""Canonical Meroitic transliteration, Unicode (U+10980-U+109FF) codec, and lacuna-barrier tokenizer.

Standard sign inventory follows Hintze (1979) and Rilly & de Voogt (2012, Table 1.1):
23 alphabetic/alphasyllabic signs (4 vocalic + 15 C(a) + 4 syllabic ne/se/te/to) plus
word divider (`:` / U+205D) and explicit epigraphic lacuna barrier (`□`).

CRITICAL RULE: No n-gram, bigram, or collocation window may ever cross a lacuna
barrier (`□`) or an inscription boundary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

LACUNA_BARRIER = "□"
WORD_DIVIDER_UNICODE = "\u205d"  # TRICOLON (standard Meroitic word divider rendering)


@dataclass(frozen=True)
class MeroiticSign:
    index: int
    canonical: str        # Hintze/Rilly ASCII-friendly canonical sign: a,e,i,o,y,w,b,p,m,n,ne,r,l,x,h,s,se,k,q,t,te,to,d
    scholarly: str        # Hintze/Rilly Unicode Latin: ḫ for x, ẖ for h
    griffith_millet: str  # Millet/Otten ASCII: E, S, s, N, x, X, tE
    ipa_approx: str       # Rilly (2010, 2016) phonological value
    sign_class: str       # vowel | consonant | syllabic
    cursive_cp: int       # U+109A0..U+109B7
    hieroglyph_cp: int    # U+10980..U+1099D

    @property
    def cursive(self) -> str:
        return chr(self.cursive_cp)

    @property
    def hieroglyph(self) -> str:
        return chr(self.hieroglyph_cp)


# Official 23-sign Meroitic inventory (Rilly & de Voogt 2012, Table 1.1; Unicode 6.1)
MEROITIC_SIGNS: Tuple[MeroiticSign, ...] = (
    MeroiticSign(1,  "a",  "a",  "a",  "a/u (init)", "vowel",     0x109A0, 0x10980),
    MeroiticSign(2,  "e",  "e",  "e",  "e/ə/∅",      "vowel",     0x109A1, 0x10981),
    MeroiticSign(3,  "i",  "i",  "i",  "i",          "vowel",     0x109A2, 0x10982),
    MeroiticSign(4,  "o",  "o",  "E",  "u/o",        "vowel",     0x109A3, 0x10983),
    MeroiticSign(5,  "y",  "y",  "y",  "ja",         "consonant", 0x109A4, 0x10984),
    MeroiticSign(6,  "w",  "w",  "w",  "wa",         "consonant", 0x109A5, 0x10985),
    MeroiticSign(7,  "b",  "b",  "b",  "ba",         "consonant", 0x109A6, 0x10986),
    MeroiticSign(8,  "p",  "p",  "p",  "pa/ba",      "consonant", 0x109A7, 0x10988),
    MeroiticSign(9,  "m",  "m",  "m",  "ma",         "consonant", 0x109A8, 0x10989),
    MeroiticSign(10, "n",  "n",  "n",  "na",         "consonant", 0x109A9, 0x1098A),
    MeroiticSign(11, "ne", "ne", "N",  "ne/n",       "syllabic",  0x109AA, 0x1098C),
    MeroiticSign(12, "r",  "r",  "r",  "ra",         "consonant", 0x109AB, 0x1098E),
    MeroiticSign(13, "l",  "l",  "l",  "la",         "consonant", 0x109AC, 0x10990),
    MeroiticSign(14, "x",  "ḫ",  "x",  "χa",         "consonant", 0x109AD, 0x10991),
    MeroiticSign(15, "h",  "ẖ",  "X",  "χʷa",        "consonant", 0x109AE, 0x10992),
    MeroiticSign(16, "s",  "s",  "S",  "sa",         "consonant", 0x109AF, 0x10993),
    MeroiticSign(17, "se", "se", "s",  "se/s",       "syllabic",  0x109B1, 0x10995),
    MeroiticSign(18, "k",  "k",  "k",  "ka",         "consonant", 0x109B2, 0x10996),
    MeroiticSign(19, "q",  "q",  "q",  "kʷa",        "consonant", 0x109B3, 0x10997),
    MeroiticSign(20, "t",  "t",  "t",  "ta",         "consonant", 0x109B4, 0x10998),
    MeroiticSign(21, "te", "te", "te", "te/t",       "syllabic",  0x109B5, 0x1099A),
    MeroiticSign(22, "to", "to", "tE", "tu/to",      "syllabic",  0x109B6, 0x1099C),
    MeroiticSign(23, "d",  "d",  "d",  "da/ɽa",      "consonant", 0x109B7, 0x1099D),
)

SIGN_BY_CANONICAL = {s.canonical: s for s in MEROITIC_SIGNS}
CANONICAL_BY_CURSIVE = {s.cursive: s.canonical for s in MEROITIC_SIGNS}
CANONICAL_BY_HIEROGLYPH = {s.hieroglyph: s.canonical for s in MEROITIC_SIGNS}

# Longest-match ordered sign list for splitting canonical transliterations into Meroitic signs
_CANONICAL_TOKENS_SORTED = ("ne", "se", "te", "to") + tuple(
    s.canonical for s in MEROITIC_SIGNS if len(s.canonical) == 1
)


def normalize_millet_token(raw_token: str) -> str:
    """Convert Kovetsky/Millet/Griffith corpus ASCII token to canonical Hintze/Rilly transliteration.

    In Kovetsky's `open_text` / `text_corpus`:
      - `S` -> plain `s` (U+109AF)
      - `s` -> syllabic `se` (U+109B1)
      - `N` -> syllabic `ne` (U+109AA)
      - `X` -> 4th h `h` (`ẖ`, U+109AE)
      - `x` -> 3rd h `x` (`ḫ`, U+109AD)
      - `E` -> `o` (U+109A3)
      - `o` -> `o`
      - `.` / `…` / `[...]` -> lacuna marker
    """
    tok = raw_token.strip()
    if not tok:
        return ""
    if re.fullmatch(r"[\.\[\]…\?□]+", tok):
        return LACUNA_BARRIER

    # Replace inline lacuna stretches with explicit barrier symbol
    tok = re.sub(r"\[[^\]]*\]", LACUNA_BARRIER, tok)
    tok = tok.replace("…", LACUNA_BARRIER)
    tok = re.sub(r"\.+", LACUNA_BARRIER, tok)

    out: List[str] = []
    i = 0
    while i < len(tok):
        ch = tok[i]
        if ch == LACUNA_BARRIER:
            if not out or out[-1] != LACUNA_BARRIER:
                out.append(LACUNA_BARRIER)
        elif ch == "S":
            out.append("s")
        elif ch == "s":
            out.append("se")
        elif ch == "N":
            out.append("ne")
        elif ch == "X":
            out.append("h")
        elif ch == "x":
            out.append("x")
        elif ch == "E":
            out.append("o")
        elif ch in ("ḫ",):
            out.append("x")
        elif ch in ("ẖ",):
            out.append("h")
        elif ch in ("š",):
            out.append("s")
        elif ch in ("ñ",):
            out.append("ne")
        elif ch in ("ê",):
            out.append("o")
        elif ch in ("z", "Z"):
            out.append("d")
        elif ch.lower() in ("a", "e", "i", "o", "y", "w", "b", "p", "m", "n", "r", "l", "k", "q", "t", "d"):
            out.append(ch.lower())
        elif ch.isdigit():
            out.append(ch)
        elif ch in ("-",):
            pass
        # Ignore editorial punctuation (?, *, (, ), :, !)
        i += 1
    return "".join(out)


def normalize_fhn_token(raw_token: str) -> str:
    """Convert FHN/Hintze narrative token (used in REM 1044 TanyidamaniNarrative.txt) to canonical form.

    In Otten's FHN narrative files:
      - `s` is plain `s`, `se` is syllabic `se`
      - `N` is syllabic `ne` (and `ne` is syllabic `ne`)
      - `X` is `h` (`ẖ`), `x` is `x` (`ḫ`)
      - `o` is `o`, `E` is `o`
      - `*letter*` denotes uncertain reading; `[.]`, `[..]`, `[…]` denote lacunae
      - editorial notes like `(EITXER-...)` are removed before calling this
    """
    tok = raw_token.strip()
    if not tok:
        return ""
    if tok.startswith("(") and tok.endswith(")") and len(tok) > 4:
        return ""
    if re.fullmatch(r"[\.\[\]…\?□\*\|]+", tok):
        return LACUNA_BARRIER

    # Handle bracketed uncertainty/lacunae
    # e.g. [.], [..], […] -> barrier; [k|m] -> barrier (ambiguous sign)
    tok = re.sub(r"\[[^\]]*[\.…\|][^\]]*\]", LACUNA_BARRIER, tok)
    tok = tok.replace("[", "").replace("]", "")
    tok = tok.replace("*", "").replace("(", "").replace(")", "").replace("?", "")
    tok = tok.replace("…", LACUNA_BARRIER)
    tok = re.sub(r"\.+", LACUNA_BARRIER, tok)

    out: List[str] = []
    for ch in tok:
        if ch == LACUNA_BARRIER:
            if not out or out[-1] != LACUNA_BARRIER:
                out.append(LACUNA_BARRIER)
        elif ch == "N":
            out.append("ne")
        elif ch == "X":
            out.append("h")
        elif ch == "x":
            out.append("x")
        elif ch == "S":
            out.append("s")
        elif ch == "E":
            out.append("o")
        elif ch in ("ḫ",):
            out.append("x")
        elif ch in ("ẖ",):
            out.append("h")
        elif ch in ("ñ",):
            out.append("ne")
        elif ch in ("ê",):
            out.append("o")
        elif ch.lower() in ("a", "e", "i", "o", "y", "w", "b", "p", "m", "n", "r", "l", "s", "k", "q", "t", "d", "h"):
            out.append(ch.lower())
        elif ch.isdigit():
            out.append(ch)
    return "".join(out)


def normalize_scholarly_form(form: str) -> str:
    """Normalize a standard scholarly Hintze/Rilly lexicon entry to canonical form."""
    s = form.strip().lower()
    s = s.replace("ḫ", "x").replace("ẖ", "h").replace("š", "s").replace("ñ", "ne").replace("ê", "o")
    s = re.sub(r"[^a-z0-9□\-]", "", s)
    return s


def canonical_to_scholarly(canonical: str) -> str:
    """Render canonical form with scholarly diacritics (ḫ for x, ẖ for h)."""
    return canonical.replace("x", "ḫ").replace("h", "ẖ")


def split_into_signs(canonical: str) -> List[str]:
    """Segment a canonical Meroitic word into its sequence of 23 signs (plus □/digits if present)."""
    signs: List[str] = []
    i = 0
    n = len(canonical)
    while i < n:
        ch = canonical[i]
        if ch == LACUNA_BARRIER:
            signs.append(LACUNA_BARRIER)
            i += 1
            continue
        if ch.isdigit():
            signs.append(ch)
            i += 1
            continue
        # Match 2-char syllabic signs first: ne, se, te, to
        if i + 2 <= n and canonical[i : i + 2] in ("ne", "se", "te", "to"):
            signs.append(canonical[i : i + 2])
            i += 2
            continue
        if ch in SIGN_BY_CANONICAL:
            signs.append(ch)
        i += 1
    return signs


def to_unicode_cursive(canonical: str) -> str:
    """Convert a canonical Meroitic word or space-separated phrase to Meroitic Cursive Unicode (U+109A0-U+109B7)."""
    parts = canonical.split()
    rendered: List[str] = []
    for part in parts:
        if part == LACUNA_BARRIER:
            rendered.append(LACUNA_BARRIER)
            continue
        buf: List[str] = []
        for sign in split_into_signs(part):
            if sign in SIGN_BY_CANONICAL:
                buf.append(SIGN_BY_CANONICAL[sign].cursive)
            elif sign == LACUNA_BARRIER:
                buf.append(LACUNA_BARRIER)
            else:
                buf.append(sign)
        rendered.append("".join(buf))
    return f" {WORD_DIVIDER_UNICODE} ".join(rendered)


def to_unicode_hieroglyphs(canonical: str) -> str:
    """Convert a canonical Meroitic word or space-separated phrase to Meroitic Hieroglyphs (U+10980-U+1099D)."""
    parts = canonical.split()
    rendered: List[str] = []
    for part in parts:
        if part == LACUNA_BARRIER:
            rendered.append(LACUNA_BARRIER)
            continue
        buf: List[str] = []
        for sign in split_into_signs(part):
            if sign in SIGN_BY_CANONICAL:
                buf.append(SIGN_BY_CANONICAL[sign].hieroglyph)
            elif sign == LACUNA_BARRIER:
                buf.append(LACUNA_BARRIER)
            else:
                buf.append(sign)
        rendered.append("".join(buf))
    return f" {WORD_DIVIDER_UNICODE} ".join(rendered)


def from_unicode_cursive(text: str) -> str:
    """Inverse mapping from Meroitic Cursive Unicode back to canonical transliteration."""
    out_words: List[str] = []
    for raw in re.split(r"[\s\u205d:]+", text.strip()):
        if not raw:
            continue
        buf: List[str] = []
        for ch in raw:
            if ch in CANONICAL_BY_CURSIVE:
                buf.append(CANONICAL_BY_CURSIVE[ch])
            elif ch == LACUNA_BARRIER:
                buf.append(LACUNA_BARRIER)
            elif ch.isdigit():
                buf.append(ch)
        if buf:
            out_words.append("".join(buf))
    return " ".join(out_words)


def tokenize_with_barriers(raw_text: str, convention: str = "millet") -> List[str]:
    """Tokenize raw Meroitic text into canonical tokens, preserving explicit □ lacuna barriers.

    Rules:
      - Any damaged token containing a lacuna inside it is split at the lacuna so that
        no unbroken adjacency bridges missing stone.
      - Consecutive barriers collapse to a single `□`.
      - Purely numeral tokens are tagged `NUM:<digits>` or kept as digits.
    """
    normalizer = normalize_millet_token if convention == "millet" else normalize_fhn_token
    tokens: List[str] = []
    for raw_tok in re.split(r"[\s:]+", raw_text.strip()):
        if not raw_tok:
            continue
        norm = normalizer(raw_tok)
        if not norm:
            continue
        if LACUNA_BARRIER in norm:
            # Split around barrier so partial damaged fragments are separated by □
            pieces = norm.split(LACUNA_BARRIER)
            for idx, piece in enumerate(pieces):
                if piece:
                    tokens.append(piece)
                if idx < len(pieces) - 1:
                    if not tokens or tokens[-1] != LACUNA_BARRIER:
                        tokens.append(LACUNA_BARRIER)
        else:
            tokens.append(norm)
    return tokens


def iter_clean_segments(tokens: Sequence[str]) -> List[List[str]]:
    """Split a token list into contiguous undamaged spans strictly bounded by □ lacuna barriers."""
    segments: List[List[str]] = []
    current: List[str] = []
    for tok in tokens:
        if tok == LACUNA_BARRIER or LACUNA_BARRIER in tok:
            if current:
                segments.append(current)
                current = []
        else:
            current.append(tok)
    if current:
        segments.append(current)
    return segments


def iter_safe_bigrams(tokens: Sequence[str]) -> Iterable[Tuple[str, str]]:
    """Yield adjacent token pairs strictly inside undamaged segments (never across □)."""
    for seg in iter_clean_segments(tokens):
        for i in range(len(seg) - 1):
            yield seg[i], seg[i + 1]


def iter_safe_windows(tokens: Sequence[str], window: int = 2) -> Iterable[Tuple[str, str]]:
    """Yield (target, context) pairs within ±window strictly inside undamaged segments (never across □)."""
    for seg in iter_clean_segments(tokens):
        n = len(seg)
        for i in range(n):
            lo = max(0, i - window)
            hi = min(n, i + window + 1)
            for j in range(lo, hi):
                if i != j:
                    yield seg[i], seg[j]
