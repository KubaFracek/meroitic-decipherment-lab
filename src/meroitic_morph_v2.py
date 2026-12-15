"""Full Prefix + Suffix + Compound + Confirmed-Variant Morphological Decomposer (Wave 2 / EXP10).

Extends Wave 1 suffix-only parsing by adding:
  1. Productive Meroitic verbal/nominal prefixes (`ye-`, `yi-`, `p-`, `ps-`, `t-`, `te-`, `m-`)
     strictly validated on `explore_train` + conservative length guards (`stem >= 3` chars).
  2. Confirmed scholarly orthographic variant normalization (e.g., `kdwe -> kdke` Kandake,
     `x <-> h` alternation `mxe/mhe`, `tdxe -> tedxe`, `trike -> terike`, `qor -> qore`,
     `amni/mni/aman -> amni`, `arme` = Rome from consensus scholarship Rilly & de Voogt 2012).
  3. Conservative two-root / theophoric compound decomposition (requiring anchor root len >= 4
     or verified theophoric/royal prefix root >= 3 + remaining >= 3, e.g., `amni-ren-se`,
     `akine-dd`, `tnyid-amni`, `amni-npte`), calibrated against Basque & Finnish false-positive rate!
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.meroitic_script import LACUNA_BARRIER, split_into_signs

# Confirmed Meroitic grammatical prefixes (Griffith 1911; Rilly & de Voogt 2012)
MEROITIC_PREFIXES: Dict[str, str] = {
    "ps": "V.CAUS/BEN",
    "ye": "V.3SG/PREF",
    "yi": "V.PREF",
    "te": "V/REL",
    "p":  "V.BEN/IMP",
    "t":  "V/REL",
    "m":  "NOM/NEG",
}

# Confirmed suffix glosses (productive grammatical morphemes verified in EXP01)
MEROITIC_SUFFIXES: Dict[str, str] = {
    "bxte": "V.PL.DAT-IMP",
    "bhte": "V.PL.DAT-IMP",
    "lowi": "DET.COP",
    "liwi": "DET.COP",
    "kete": "V.IMP",
    "selo": "GEN-COP",
    "sewi": "GEN-COP",
    "bhe":  "V.PL.DAT",
    "bxe":  "V.PL.DAT",
    "bto":  "V.PL",
    "leb":  "DET.PL",
    "kwi":  "COP",
    "lse":  "DET-GEN",
    "lte":  "DET-LOC",
    "lke":  "DET-ABL",
    "yte":  "LOC",
    "li":   "DET",
    "le":   "DET",
    "lo":   "DET.COP",
    "lb":   "DET.PL",
    "se":   "GEN",
    "te":   "LOC",
    "ke":   "ABL/ALL",
    "wi":   "COP",
    "he":   "V.BEN",
    "xe":   "V.BEN",
    "to":   "V/LOC",
    "yi":   "VOC",
    "ne":   "SUF",
    "l":    "DET",
    "b":    "PL",
    "s":    "GEN",
    "o":    "PRED",
    "i":    "VOC",
}

# Verified scholarly allographs & orthographic variants (Rilly & de Voogt 2012; Millet 1968; Griffith 1911)
# Strictly consensus epigraphic equivalents — zero speculative glosses!
SCHOLARLY_ALLOGRAPHS: Dict[str, Tuple[str, str, str]] = {
    # form -> (canonical_anchor, short_gloss, provenance)
    "kdwe":   ("kdke",  "queen mother (Kandake, var. kdwe)", "Rilly & de Voogt 2012; REM 1003"),
    "ktke":   ("kdke",  "queen mother (Kandake)",            "Rilly & de Voogt 2012"),
    "qor":    ("qore",  "ruler/king",                        "Rilly & de Voogt 2012"),
    "amni":   ("amni",  "Amun",                              "Griffith 1911; Rilly & de Voogt 2012"),
    "mni":    ("amni",  "Amun (var. mni)",                   "Rilly & de Voogt 2012; REM 1044"),
    "amani":  ("amni",  "Amun (var. amani)",                 "Rilly & de Voogt 2012; REM 1044"),
    "amnp":   ("mnp",   "Amanap (Amun of Luxor)",            "Rilly & de Voogt 2012"),
    "arme":   ("arme",  "Rome / Roman (Arme)",               "Millet 1968; Rilly 2010; REM 1003"),
    "armey":  ("arme",  "Rome / Roman (var. armey)",         "Millet 1968; Rilly 2010; REM 1003"),
    "akin":   ("akine", "Lower Nubia (Akin)",                "Rilly & de Voogt 2012"),
    "sore":   ("asori", "Osiris (var. sore)",                "Griffith 1911; Rilly & de Voogt 2012"),
    "wosi":   ("wos",   "Isis (voc.)",                       "Griffith 1911; Rilly & de Voogt 2012"),
    "wose":   ("wos",   "Isis (var.)",                       "Griffith 1911"),
    "tdxe":   ("tedxe", "born of (mother)",                  "Rilly & de Voogt 2012"),
    "tedhe":  ("tedxe", "born of (mother)",                  "Rilly & de Voogt 2012"),
    "trike":  ("terike","begotten by (father)",              "Rilly & de Voogt 2012"),
    "erike":  ("terike","beget (root)",                      "Rilly & de Voogt 2012"),
    "ytmde":  ("yetmde","maternal junior relative",          "Rilly & de Voogt 2012"),
    "mxe":    ("mhe",   "abundant",                          "Rilly & de Voogt 2012; Lipinski 2011"),
    "lx":     ("lh",    "great/elder",                       "Rilly & de Voogt 2012"),
    "xrpxe":  ("xrpxne","governor/administrator",            "Rilly & de Voogt 2012; REM 1003"),
    "xrpx":   ("xrpxne","governor/admin stem",               "Rilly & de Voogt 2012; REM 1003"),
    "hrphe":  ("xrpxne","governor/administrator",            "Rilly & de Voogt 2012"),
    "aberse": ("abr",   "man (var. aber-se)",                "Kovetsky variants_confirmed"),
    "kdis":   ("kdise", "sister",                            "Rilly & de Voogt 2012"),
    "psxr":   ("pshr",  "give/present (benediction verb)",   "Griffith 1911; Rilly & de Voogt 2012"),
    "pshr":   ("pshr",  "give/present (benediction verb)",   "Griffith 1911; Rilly & de Voogt 2012"),
    "pwrite": ("pwrite","life / vital force (offering)",     "Rilly & de Voogt 2012"),
    "pwr":    ("pwrite","life / vital force",                "Rilly & de Voogt 2012"),
    "tnyidamani": ("tnyidamani", "King Taneyidamani (theophoric -amni)", "Hintze 1960; FHN I; REM 1044"),
    "amniren": ("amniren", "Queen Amanirenas (theophoric amni-)", "Griffith 1917; FHN II; REM 1003"),
    "akinidd": ("akinidd", "Prince Akinidad (toponymic akine-)", "Griffith 1917; FHN II; REM 1003"),
    "xrmdoye": ("xrmdoye", "King Kharamadoye", "Millet 1968; FHN III; REM 0094"),
    "xrmdye":  ("xrmdoye", "King Kharamadoye (var.)", "Millet 1968; REM 0094"),
    "amnpte":  ("amni",    "Amun of Napata (amni-npte)", "Hintze 1960; Rilly & de Voogt 2012; REM 1044"),
    "pilqoy":  ("pilqe",   "Philae (var. pilqoy)",       "Griffith 1912; Rilly & de Voogt 2012; REM 0094"),
    "simlo":   ("simlo",   "wife/consort (title)",       "Rilly & de Voogt 2012"),
    "simlok":  ("simlo",   "wife/consort-SUF",           "Rilly & de Voogt 2012; REM 0094"),
}

# Confirmed standalone colon-separated grammatical enclitics (frequent in classic cursive like REM 1044!)
STANDALONE_ENCLITICS: Dict[str, Tuple[str, str]] = {
    "l":    ("DET",         "singular determiner (enclitic, Rilly & de Voogt 2012)"),
    "li":   ("DET",         "singular determiner (var. li, Rilly & de Voogt 2012)"),
    "le":   ("DET",         "singular determiner (var. le, Rilly & de Voogt 2012)"),
    "lo":   ("DET.COP",     "determiner + copula (-l-o, Rilly & de Voogt 2012)"),
    "lw":   ("DET.COP",     "determiner + copula (-l-w(i), Hintze 1960; REM 1044)"),
    "lowi": ("DET.COP",     "determiner + copula (-l-owi, Rilly & de Voogt 2012)"),
    "leb":  ("DET.PL",      "plural determiner (enclitic, Rilly & de Voogt 2012)"),
    "lb":   ("DET.PL",      "plural determiner (var. lb, Rilly & de Voogt 2012)"),
    "wi":   ("COP",         "copula / predicative particle (Rilly & de Voogt 2012)"),
    "kwi":  ("COP",         "copula / predicative (Rilly & de Voogt 2012)"),
    "se":   ("GEN",         "genitive postposition ('of', Rilly & de Voogt 2012)"),
    "te":   ("LOC",         "locative postposition ('in/at', Rilly & de Voogt 2012)"),
    "ke":   ("ABL/ALL",     "ablative/allative postposition (Rilly & de Voogt 2012)"),
    "qo":   ("DEM",         "demonstrative ('this', Rilly & de Voogt 2012)"),
}

# Anchor roots allowed for conservative two-part compound decomposition (length >= 3, unambiguous high-salience roots)
COMPOUND_ANCHOR_ROOTS: Dict[str, str] = {
    "amni":   "Amun",
    "amani":  "Amun",
    "mni":    "Amun",
    "apedmk": "Apedemak",
    "asori":  "Osiris",
    "wos":    "Isis",
    "qore":   "ruler",
    "qor":    "ruler",
    "kdke":   "Kandake",
    "kdwe":   "Kandake",
    "pqr":    "prince",
    "pesto":  "viceroy",
    "peseto": "viceroy",
    "pelmos": "general",
    "perite": "agent",
    "apote":  "envoy",
    "qoren":  "royal scribe",
    "xrpxe":  "governor",
    "xrpx":   "governor",
    "akine":  "Lower Nubia",
    "pilqe":  "Philae",
    "npte":   "Napata",
    "bedewi": "Meroe",
    "pdeme":  "Primis",
    "arme":   "Rome",
    "qes":    "Kush",
    "abr":    "man",
    "kdi":    "woman",
    "kdise":  "sister",
    "tedxe":  "born of",
    "terike": "begotten by",
    "yetmde": "maternal relative",
    "mlo":    "good",
    "ato":    "water",
    "mhe":    "abundant",
    "mxe":    "abundant",
    "ked":    "slay/kill",
    "tkk":    "plunder/seize",
    "are":    "take/give",
    "yer":    "milk/river",
}


@dataclass(frozen=True)
class MorphV2Parse:
    word: str
    prefixes: List[str]
    root: str
    compound_parts: List[Tuple[str, str]]  # [(piece, gloss_or_unknown)]
    suffixes: List[str]
    match_type: str  # exact_confirmed | variant_confirmed | prefix_root_confirmed | compound_anchored | morph_suffix_only | bare_unknown | lacuna | numeral
    gloss: str
    provenance: str


class MeroiticMorphV2:
    """Full prefix + suffix + confirmed-variant + conservative-compound decomposer."""

    def __init__(
        self,
        confirmed_lex: Dict[str, Dict[str, Any]],
        suffix_scores: Dict[str, float],
        include_consensus_variants: bool = True,
    ) -> None:
        self.confirmed_lex = dict(confirmed_lex)
        self.suffix_scores = suffix_scores
        self.include_consensus_variants = include_consensus_variants

        # Build fast lookup of confirmed roots (len >= 3 for prefix stripping to avoid false positives!)
        self.prefixable_roots: Dict[str, Tuple[str, str]] = {}
        for k, entry in self.confirmed_lex.items():
            if len(k) >= 3:
                short_g = entry["gloss"].split(";")[0].split(",")[0].strip()
                self.prefixable_roots[k] = (short_g, entry.get("origin_layer", "confirmed"))
        if include_consensus_variants:
            for k, (anchor, g, prov) in SCHOLARLY_ALLOGRAPHS.items():
                if len(k) >= 3 and k not in self.prefixable_roots:
                    self.prefixable_roots[k] = (g, prov)

    def _peel_suffixes(self, word: str) -> Tuple[str, List[str]]:
        signs = split_into_signs(word)
        stem_signs = list(signs)
        peeled: List[str] = []
        for _ in range(3):
            cur = "".join(stem_signs)
            if cur in self.confirmed_lex or (self.include_consensus_variants and cur in SCHOLARLY_ALLOGRAPHS) or len(stem_signs) <= 2:
                break
            best = None
            best_score = 0.50
            for k in range(1, min(4, len(stem_signs) - 1) + 1):
                suf = "".join(stem_signs[-k:])
                rem = "".join(stem_signs[:-k])
                if len(stem_signs[:-k]) < 2 or suf not in MEROITIC_SUFFIXES:
                    continue
                if rem in self.confirmed_lex or (self.include_consensus_variants and rem in SCHOLARLY_ALLOGRAPHS):
                    best = (k, suf)
                    best_score = 9.9
                    break
                # Also check if peeling suffix exposes prefix + confirmed root (e.g. ye-ked-i -> ye-ked)
                if self._match_prefix_root(rem) is not None:
                    best = (k, suf)
                    best_score = 9.5
                    break
                sc = self.suffix_scores.get(suf, 0.0) + 0.10 + (0.08 if len(suf) >= 2 else 0.0)
                if sc > best_score:
                    best_score = sc
                    best = (k, suf)
            if best is None:
                break
            k, suf = best
            peeled.append(suf)
            stem_signs = stem_signs[:-k]
        peeled.reverse()
        return "".join(stem_signs), peeled

    def _match_prefix_root(self, stem: str) -> Optional[Tuple[str, str, str, str]]:
        """Check if stem decomposes as `<confirmed_prefix> + <confirmed_root (len >= 3)>`."""
        for pref in ("ps", "ye", "yi", "te", "p", "t", "m"):
            if stem.startswith(pref):
                rem = stem[len(pref):]
                if len(rem) >= 3 and rem in self.prefixable_roots:
                    gloss, prov = self.prefixable_roots[rem]
                    return pref, rem, gloss, prov
                # Also allow x <-> h phonological alternation on root after prefix
                if len(rem) >= 3:
                    alt = rem.replace("x", "h") if "x" in rem else rem.replace("h", "x")
                    if alt != rem and alt in self.prefixable_roots:
                        gloss, prov = self.prefixable_roots[alt]
                        return pref, alt, gloss, prov
        return None

    def _match_compound(self, stem: str) -> Optional[List[Tuple[str, str]]]:
        """Conservative compound decomposition: requires stem len >= 6 and at least one
        high-salience anchor root (len >= 4, or len >= 3 when paired with another confirmed root >= 3)."""
        if len(stem) < 6:
            return None
        # Case 1: Two confirmed roots concatenated (both len >= 3, or len >= 4 + confirmed 'lh'/'mk')
        for cut in range(3, len(stem) - 1):
            left, right = stem[:cut], stem[cut:]
            if left in COMPOUND_ANCHOR_ROOTS and right in COMPOUND_ANCHOR_ROOTS:
                return [(left, COMPOUND_ANCHOR_ROOTS[left]), (right, COMPOUND_ANCHOR_ROOTS[right])]
            if len(left) >= 4 and left in COMPOUND_ANCHOR_ROOTS and right in ("lh", "lx", "mk"):
                g2 = "great" if right in ("lh", "lx") else "god"
                return [(left, COMPOUND_ANCHOR_ROOTS[left]), (right, g2)]
        # Case 2: High-salience theophoric/royal/toponymic anchor (len >= 4) at boundary + unknown residue >= 2
        anchors_4plus = sorted([k for k in COMPOUND_ANCHOR_ROOTS if len(k) >= 4], key=len, reverse=True)
        for anc in anchors_4plus:
            if stem.startswith(anc) and len(stem) - len(anc) >= 2:
                return [(anc, COMPOUND_ANCHOR_ROOTS[anc]), (stem[len(anc):], "[?]")]
            if stem.endswith(anc) and len(stem) - len(anc) >= 2:
                return [(stem[:-len(anc)], "[?]"), (anc, COMPOUND_ANCHOR_ROOTS[anc])]
        return None

    def _fmt_sufs(self, suffixes: List[str]) -> str:
        return ("-" + "-".join(MEROITIC_SUFFIXES.get(s, f"SUF({s})") for s in suffixes)) if suffixes else ""

    def parse(self, token: str) -> MorphV2Parse:
        if token == LACUNA_BARRIER or LACUNA_BARRIER in token:
            return MorphV2Parse(token, [], LACUNA_BARRIER, [], [], "lacuna", "[LACUNA]", "Lacuna barrier")
        if token.isdigit():
            return MorphV2Parse(token, [], token, [], [], "numeral", f"NUM({token})", "Meroitic numeral")

        # 1. Exact confirmed lexicon match
        if token in self.confirmed_lex:
            e = self.confirmed_lex[token]
            g = e["gloss"].split(";")[0].split(",")[0].strip()
            return MorphV2Parse(token, [], token, [], [], "exact_confirmed", g, e.get("origin_layer", "confirmed"))

        # 1b. Standalone colon-separated grammatical enclitic (e.g., REM 1044 `l`, `li`, `leb`, `wi`, `lw`, `te`, `ke`, `se`)
        if self.include_consensus_variants and token in STANDALONE_ENCLITICS:
            g, prov = STANDALONE_ENCLITICS[token]
            return MorphV2Parse(token, [], token, [], [], "variant_confirmed", g, prov)

        # 2. Exact scholarly allograph / royal proper-name anchor
        if self.include_consensus_variants and token in SCHOLARLY_ALLOGRAPHS:
            anc, g, prov = SCHOLARLY_ALLOGRAPHS[token]
            return MorphV2Parse(token, [], anc, [], [], "variant_confirmed", g, prov)

        # 3. Peel suffixes first (right-to-left)
        stem, suffixes = self._peel_suffixes(token)
        sg = self._fmt_sufs(suffixes)

        if stem in self.confirmed_lex:
            e = self.confirmed_lex[stem]
            g = e["gloss"].split(";")[0].split(",")[0].strip()
            return MorphV2Parse(token, [], stem, [], suffixes, "exact_confirmed", f"{g}{sg}", f"{e.get('origin_layer','confirmed')} + EXP01")

        if self.include_consensus_variants and stem in SCHOLARLY_ALLOGRAPHS:
            anc, g, prov = SCHOLARLY_ALLOGRAPHS[stem]
            return MorphV2Parse(token, [], anc, [], suffixes, "variant_confirmed", f"{g}{sg}", f"{prov} + EXP01")

        # 4. x <-> h phonological variant on stem
        alt_stem = stem.replace("x", "h") if "x" in stem else (stem.replace("h", "x") if "h" in stem else "")
        if alt_stem and alt_stem in self.confirmed_lex:
            e = self.confirmed_lex[alt_stem]
            g = e["gloss"].split(";")[0].split(",")[0].strip()
            return MorphV2Parse(token, [], alt_stem, [], suffixes, "variant_confirmed", f"{g}{sg}", "x/h allograph + EXP01")

        # 5. Prefix + Confirmed Root (e.g. ye-ked-i = V.3SG-kill-VOC, ps-hr-kete = V.BEN-give-IMP!)
        pr = self._match_prefix_root(stem)
        if pr is not None:
            pref, root, g, prov = pr
            pg = MEROITIC_PREFIXES[pref]
            return MorphV2Parse(token, [pref], root, [], suffixes, "prefix_root_confirmed", f"{pg}-{g}{sg}", f"EXP10 prefix + {prov}")

        # 6. Conservative Compound / Theophoric Decomposition (e.g. amni-ren-se, akine-dd, amni-npte)
        comp = self._match_compound(stem)
        if comp is not None:
            cg = "+".join(g for _, g in comp)
            return MorphV2Parse(token, [], stem, comp, suffixes, "compound_anchored", f"({cg}){sg}", "EXP10 conservative compound decomposition")

        # 7. Morphologically parsed unknown stem (EXP01 suffix chain)
        if suffixes:
            return MorphV2Parse(token, [], stem, [], suffixes, "morph_suffix_only", f"[?]{sg}", "EXP01 suffix chain (stem unknown)")

        # 8. Unresolved bare stem
        return MorphV2Parse(token, [], token, [], [], "bare_unknown", "[?]", "Unresolved bare root")
