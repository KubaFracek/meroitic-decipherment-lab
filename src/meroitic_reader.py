"""Deterministic Meroitic Interlinear Reader & SOV Clause Translator CLI v3 (`src/meroitic_reader.py`).

Calibrated 4-Tier Confidence Architecture (zero hallucinated translations):
  - Tier A: Confirmed       — Confirmed Meroitic consensus lexicon (200 Layer A1 forms from Griffith /
                              Rilly & de Voogt 2012 / agreed-by-two-scholars / Wiktionary), verified
                              variants/enclitics/onomasticon (105 Layer A2), EXP10 prefixed verbs &
                              compounds, OR zero-leakage syntactic onomastic/toponymic slots
                              (`[PN: deceased]`, `[PN: mother]`, `[PN: father]`, `[PN: kinsman]`,
                              `[TOPONYM]-LOC`) inferred strictly from grammatical Meroitic frames!
  - Tier B: Corroborated    — EXP19 Multi-Signal Corroborated scholarly glosses (11 entries) + EXP03
                              BH-FDR Egyptian/Demotic phonological loanword candidates (14 entries).
                              STRICTLY QUARANTINED (0 hits) when `--strict-blind` is set!
  - Tier C: Morph. Parsed   — Unknown lexical root `[?]` with EXP01 agglutinative suffix chain.
  - Tier D: Unresolved/Gap  — Explicit lacuna barrier (`□` -> `[LACUNA]`) or bare unresolved stem `[?]`.

Usage:
  python -m src.meroitic_reader --rem "REM 1003" --max-tokens 40 --translate
  python -m src.meroitic_reader --rem "REM 1003" --witness fhn --max-tokens 45 --strict-blind --translate
  python -m src.meroitic_reader --rem "REM 1044" --strict-blind --max-tokens 40 --translate
  python -m src.meroitic_reader --text "wos asori ato mhe pshrkete" --translate
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_morph_v2 import MeroiticMorphV2
from src.meroitic_script import (
    LACUNA_BARRIER,
    canonical_to_scholarly,
    to_unicode_cursive,
    tokenize_with_barriers,
)
from experiments.exp23_contextual_wsd_and_3witness_rem1003.run import disambiguate_homograph

PROCESSED_DIR = ROOT / "data" / "processed"

CLAUSE_FINAL_MARKERS = {"lowi", "liwi", "lw", "lo", "wi", "kwi", "kete", "bhe", "bxe", "bxte", "bhte"}
TITLE_DEITY_TRIGGERS = {"ant", "pelmos", "pesto", "peseto", "perite", "apote", "qoren", "amni", "mni", "wos", "asori", "apedmk", "mk"}


@dataclass(frozen=True)
class TokenAnalysis:
    index: int
    token_canonical: str
    token_scholarly: str
    unicode_cursive: str
    stem: str
    prefixes: List[str]
    suffixes: List[str]
    match_type: str
    tier: str          # Tier A | Tier B | Tier C | Tier D
    tier_label: str
    gloss: str
    provenance: str


class MeroiticInterlinearReader:
    """Deterministic interlinear analyzer & SOV clause translator v3."""

    def __init__(
        self,
        strict_blind: bool = False,
        processed_dir: Path = PROCESSED_DIR,
        use_v2_morph: bool = True,
        use_v3_lexicon: bool = True,
    ) -> None:
        self.strict_blind = strict_blind
        self.processed_dir = processed_dir
        self.use_v2_morph = use_v2_morph
        self.use_v3_lexicon = use_v3_lexicon

        lex_base = json.loads((processed_dir / "meroitic_known_lexicon.json").read_text(encoding="utf-8"))
        morph_data = json.loads((processed_dir / "exp01_morphology_model.json").read_text(encoding="utf-8"))
        self.suffix_scores: Dict[str, float] = morph_data["all_suffix_scores"]

        self.confirmed_lex: Dict[str, Dict[str, Any]] = {}
        for entry in lex_base["lexical_entries"]:
            self.confirmed_lex[entry["canonical"]] = entry
            for var in entry.get("variants", []):
                if var not in self.confirmed_lex:
                    self.confirmed_lex[var] = entry

        # Load Wave 3 Layer A1 consensus + Layer A2 verified variants/onomasticon/enclitics (ZERO test-doc leakage!)
        v3_path = processed_dir / "meroitic_lexicon_v3.json"
        if use_v3_lexicon and v3_path.exists():
            lex_v3 = json.loads(v3_path.read_text(encoding="utf-8"))
            for k, e in lex_v3["layer_a1"].items():
                if k not in self.confirmed_lex:
                    self.confirmed_lex[k] = {
                        "canonical": k,
                        "gloss": e["gloss"],
                        "origin_layer": e["layer"],
                        "sources": [e["provenance"]],
                    }
            for k, e in lex_v3["layer_a2"].items():
                if k not in self.confirmed_lex:
                    self.confirmed_lex[k] = {
                        "canonical": k,
                        "gloss": e["gloss"],
                        "origin_layer": e["layer"],
                        "sources": [e["provenance"]],
                    }

        self.morph_v2 = MeroiticMorphV2(
            self.confirmed_lex,
            self.suffix_scores,
            include_consensus_variants=use_v2_morph,
        )

        # Tier B candidates (EXP19 multi-signal corroborated + EXP03 BH-FDR Egyptian) — STRICTLY QUARANTINED in strict_blind!
        self.tier_b_candidates: Dict[str, Dict[str, Any]] = {}
        if not strict_blind:
            exp19_path = processed_dir / "exp19_conflict_trial.json"
            if exp19_path.exists():
                exp19 = json.loads(exp19_path.read_text(encoding="utf-8"))
                for d in exp19.get("corroborated_multi_signal", []):
                    hw = d["headword"]
                    if hw not in self.confirmed_lex:
                        self.tier_b_candidates[hw] = {
                            "gloss_tag": d["proposed_gloss"].split(";")[0].split(",")[0].strip(),
                            "provenance": f"EXP19 multi-signal corroborated ({d['scholarly_status']}, PPMI rank #{d['ppmi_proposed_rank']})",
                        }
            egy_path = processed_dir / "exp03_egyptian_calibration.json"
            if egy_path.exists():
                egy_data = json.loads(egy_path.read_text(encoding="utf-8"))
                for c in egy_data.get("blind_screening", {}).get("passing_candidates", []):
                    if c.get("passes_bh_fdr_005") and c["meroitic"] not in self.tier_b_candidates:
                        self.tier_b_candidates[c["meroitic"]] = {
                            "gloss_tag": f"?~Eg:{c['egyptian_form']}",
                            "provenance": f"EXP03 BH-FDR q={c['bh_q_value']} (sim={c['calibrated_similarity']}, {c['tla_kellia_id']})",
                        }

    def analyze_token(self, token: str, index: int = 0) -> TokenAnalysis:
        p = self.morph_v2.parse(token)

        if p.match_type == "lacuna":
            return TokenAnalysis(
                index=index,
                token_canonical=LACUNA_BARRIER,
                token_scholarly=LACUNA_BARRIER,
                unicode_cursive=LACUNA_BARRIER,
                stem=LACUNA_BARRIER,
                prefixes=[],
                suffixes=[],
                match_type="lacuna",
                tier="Tier D",
                tier_label="Unresolved/Lacuna",
                gloss="[LACUNA]",
                provenance="Epigraphic stone gap barrier (no cross-gap context)",
            )

        if p.match_type in ("numeral", "exact_confirmed", "variant_confirmed", "prefix_root_confirmed", "compound_anchored"):
            return TokenAnalysis(
                index=index,
                token_canonical=token,
                token_scholarly=canonical_to_scholarly(token),
                unicode_cursive=token if p.match_type == "numeral" else to_unicode_cursive(token),
                stem=p.root,
                prefixes=list(p.prefixes),
                suffixes=list(p.suffixes),
                match_type=p.match_type,
                tier="Tier A",
                tier_label="Confirmed",
                gloss=p.gloss,
                provenance=p.provenance,
            )

        if not self.strict_blind:
            cand = self.tier_b_candidates.get(token) or self.tier_b_candidates.get(p.root)
            if cand is not None:
                suf_part = p.gloss[3:] if p.gloss.startswith("[?]") else ""
                return TokenAnalysis(
                    index=index,
                    token_canonical=token,
                    token_scholarly=canonical_to_scholarly(token),
                    unicode_cursive=to_unicode_cursive(token),
                    stem=p.root,
                    prefixes=list(p.prefixes),
                    suffixes=list(p.suffixes),
                    match_type="tier_b_corroborated",
                    tier="Tier B",
                    tier_label="Corroborated Candidate",
                    gloss=f"[{cand['gloss_tag']}]{suf_part}",
                    provenance=cand["provenance"],
                )

        if p.match_type == "morph_suffix_only":
            # EXP25/EXP29: Distinguish native Meroitic `ps-` causative/benefactive verbal prefix
            if token.startswith("ps") and len(token) >= 4 and p.root.startswith("ps") and not p.prefixes:
                if len(p.root) >= 3:
                    inner_root = p.root[2:]
                    rem_sufs = list(p.suffixes)
                    suf_str = p.gloss[3:] if p.gloss.startswith("[?]") else ""
                elif p.suffixes:
                    # Guard against over-stripping leaving bare `ps` (e.g. `psoheb` -> `ps-o-he-b`)
                    inner_root = p.suffixes[0]
                    rem_sufs = list(p.suffixes[1:])
                    suf_str = ("-" + "-".join(rem_sufs)) if rem_sufs else ""
                else:
                    inner_root = ""
                    rem_sufs = []
                    suf_str = ""
                if inner_root:
                    return TokenAnalysis(
                        index=index,
                        token_canonical=token,
                        token_scholarly=canonical_to_scholarly(token),
                        unicode_cursive=to_unicode_cursive(token),
                        stem=inner_root,
                        prefixes=["ps"],
                        suffixes=rem_sufs,
                        match_type="ps_verbal_prefix_parsed",
                        tier="Tier C",
                        tier_label="Morphologically Parsed",
                        gloss=f"V.CAUS-[?]{suf_str}",
                        provenance="EXP25/EXP29 native Meroitic ps- causative/benefactive verbal prefix (non-Egyptian)",
                    )
            return TokenAnalysis(
                index=index,
                token_canonical=token,
                token_scholarly=canonical_to_scholarly(token),
                unicode_cursive=to_unicode_cursive(token),
                stem=p.root,
                prefixes=list(p.prefixes),
                suffixes=list(p.suffixes),
                match_type=p.match_type,
                tier="Tier C",
                tier_label="Morphologically Parsed",
                gloss=p.gloss,
                provenance=p.provenance,
            )

        # EXP25/EXP29: Bare unknown starting with native verbal prefix `ps-` (len >= 4)
        if token.startswith("ps") and len(token) >= 4 and p.root.startswith("ps"):
            inner_root = p.root[2:]
            return TokenAnalysis(
                index=index,
                token_canonical=token,
                token_scholarly=canonical_to_scholarly(token),
                unicode_cursive=to_unicode_cursive(token),
                stem=inner_root,
                prefixes=["ps"],
                suffixes=[],
                match_type="ps_verbal_prefix_parsed",
                tier="Tier C",
                tier_label="Morphologically Parsed",
                gloss="V.CAUS-[?]",
                provenance="EXP25/EXP29 native Meroitic ps- causative/benefactive verbal prefix (non-Egyptian)",
            )

        return TokenAnalysis(
            index=index,
            token_canonical=token,
            token_scholarly=canonical_to_scholarly(token),
            unicode_cursive=to_unicode_cursive(token),
            stem=p.root,
            prefixes=[],
            suffixes=[],
            match_type="bare_unknown",
            tier="Tier D",
            tier_label="Unresolved/Lacuna",
            gloss="[?]",
            provenance="Unresolved lexical root (no confirmed or BH-FDR anchor)",
        )

    def _apply_syntactic_onomastic_frames(self, analyses: List[TokenAnalysis]) -> List[TokenAnalysis]:
        """Zero-leakage syntactic slot pass (strictly within undamaged spans, never crossing □!):
        Identifies personal-name and cult-toponym slots purely from Meroitic grammar:
          - After `asori`/`soreyi` invocation -> `[PN: deceased]`
          - Before `tedxe*`/`tdxe*` ("born of") -> `[PN: mother]`
          - Before `terike*`/`trike*` ("begotten by") -> `[PN: father]`
          - Before `yetmde*` ("maternal relative of") -> `[PN: kinsman]`
          - Unknown `-te`/`-yte` (LOC) token immediately after a confirmed title/deity -> `[TOPONYM]-LOC`
        """
        out = list(analyses)
        n = len(out)
        for i in range(n):
            a = out[i]
            if a.tier not in ("Tier C", "Tier D") or a.token_canonical == LACUNA_BARRIER or len(a.token_canonical) < 3:
                continue
            prev_a = out[i - 1] if i > 0 and out[i - 1].token_canonical != LACUNA_BARRIER else None
            next_a = out[i + 1] if i + 1 < n and out[i + 1].token_canonical != LACUNA_BARRIER else None

            role_gloss = None
            role_prov = None
            if next_a and next_a.token_canonical.startswith(("tedxe", "tdxe", "tedhe")):
                role_gloss = f"[PN: mother '{a.token_scholarly}']"
                role_prov = "Syntactic funerary frame (<MOTHER> tedxe-l)"
            elif next_a and next_a.token_canonical.startswith(("terike", "trike")):
                role_gloss = f"[PN: father '{a.token_scholarly}']"
                role_prov = "Syntactic funerary frame (<FATHER> terike-l)"
            elif next_a and next_a.token_canonical.startswith(("yetmde", "ytmde")):
                role_gloss = f"[PN: kinsman '{a.token_scholarly}']"
                role_prov = "Syntactic funerary frame (<KIN> yetmde-l)"
            elif prev_a and prev_a.token_canonical.startswith(("asor", "sorey")):
                role_gloss = f"[PN: deceased '{a.token_scholarly}']"
                role_prov = "Syntactic funerary frame (wos asori <DECEASED>)"
            elif prev_a and prev_a.stem in TITLE_DEITY_TRIGGERS and any(s in ("te", "yte") for s in a.suffixes):
                role_gloss = f"[TOPONYM '{canonical_to_scholarly(a.stem)}']-LOC"
                role_prov = f"Syntactic title/deity locative frame ({prev_a.stem} <PLACE>-te)"

            if role_gloss:
                out[i] = TokenAnalysis(
                    index=a.index,
                    token_canonical=a.token_canonical,
                    token_scholarly=a.token_scholarly,
                    unicode_cursive=a.unicode_cursive,
                    stem=a.stem,
                    prefixes=a.prefixes,
                    suffixes=a.suffixes,
                    match_type="syntactic_onomastic_slot",
                    tier="Tier A",
                    tier_label="Confirmed",
                    gloss=role_gloss,
                    provenance=role_prov,
                )
        return out

    def translate_sov_clauses(self, analyses: List[TokenAnalysis]) -> List[Dict[str, Any]]:
        """Segment undamaged spans into SOV clauses and emit transparent English readings with `[?]`."""
        clauses: List[List[TokenAnalysis]] = []
        cur: List[TokenAnalysis] = []
        for a in analyses:
            if a.token_canonical == LACUNA_BARRIER:
                if cur:
                    clauses.append(cur)
                    cur = []
                continue
            cur.append(a)
            is_final = (
                a.token_canonical in CLAUSE_FINAL_MARKERS
                or any(s in CLAUSE_FINAL_MARKERS for s in a.suffixes)
                or len(cur) >= 12
            )
            if is_final:
                clauses.append(cur)
                cur = []
        if cur:
            clauses.append(cur)

        rendered = []
        for idx, cl in enumerate(clauses, start=1):
            mero_str = " ".join(x.token_scholarly for x in cl)
            uni_str = " ⁝ ".join(x.unicode_cursive for x in cl)
            # Clean readable English gloss with SOV formula smoothing (never inventing meanings!)
            gloss_parts = []
            for x in cl:
                g = x.gloss
                if g in ("DET", "DET.PL", "GEN", "LOC", "ABL/ALL", "COP", "DET.COP"):
                    if gloss_parts:
                        gloss_parts[-1] = f"{gloss_parts[-1]} [{g}]"
                    else:
                        gloss_parts.append(f"[{g}]")
                else:
                    gloss_parts.append(g)
            eng = " · ".join(gloss_parts)
            # Apply verified multi-word formulaic phrasing polish
            eng = eng.replace("Isis · Osiris", "O Isis, O Osiris")
            eng = eng.replace("water · abundant", "abundant water")
            eng = eng.replace("bread · abundant", "abundant bread")
            n_resolved = sum(1 for x in cl if x.tier in ("Tier A", "Tier B"))
            rendered.append({
                "clause_index": idx,
                "n_tokens": len(cl),
                "resolved_share": round(n_resolved / max(1, len(cl)), 3),
                "meroitic": mero_str,
                "unicode_cursive": uni_str,
                "sov_gloss": eng,
            })
        return rendered

    def _apply_contextual_wsd(self, analyses: List[TokenAnalysis]) -> List[TokenAnalysis]:
        """EXP23 Contextual Homograph WSD (strictly within undamaged segments, never crossing □!).
        Disambiguates high-frequency homographs `l` (DET vs 'give'), `wi` (COP vs 'brother'),
        `at` ('bread' vs 'priest'), `to` ('earth/land' vs V/LOC), and `ar` ('boy/child' vs 'take').
        """
        out = list(analyses)
        n = len(out)
        for i, a in enumerate(out):
            if a.token_canonical not in ("l", "wi", "at", "to", "ar"):
                continue
            prev_t = out[i - 1].token_canonical if (i > 0 and out[i - 1].token_canonical != LACUNA_BARRIER) else ""
            next_t = out[i + 1].token_canonical if (i + 1 < n and out[i + 1].token_canonical != LACUNA_BARRIER) else ""
            sense, rationale = disambiguate_homograph(a.token_canonical, prev_t, next_t)
            if sense:
                out[i] = TokenAnalysis(
                    index=a.index,
                    token_canonical=a.token_canonical,
                    token_scholarly=a.token_scholarly,
                    unicode_cursive=a.unicode_cursive,
                    stem=a.stem,
                    prefixes=a.prefixes,
                    suffixes=a.suffixes,
                    match_type="contextual_wsd",
                    tier="Tier A",
                    tier_label="Confirmed",
                    gloss=sense,
                    provenance=rationale,
                )
        return out

    def analyze_tokens(
        self,
        tokens: List[str],
        max_tokens: Optional[int] = None,
        include_clauses: bool = False,
        rem_id_for_zones: Optional[str] = None,
    ) -> Dict[str, Any]:
        subset = tokens[:max_tokens] if (max_tokens is not None and max_tokens > 0) else tokens
        analyses = [self.analyze_token(t, i) for i, t in enumerate(subset)]
        if self.use_v3_lexicon:
            analyses = self._apply_contextual_wsd(analyses)
            analyses = self._apply_syntactic_onomastic_frames(analyses)

        tier_counts = collections.Counter(a.tier for a in analyses)
        n_total = len(analyses)
        n_non_gap = sum(1 for a in analyses if a.token_canonical != LACUNA_BARRIER)
        payload: Dict[str, Any] = {
            "strict_blind": self.strict_blind,
            "reader_version": "v5_ps_napatan" if self.use_v3_lexicon else ("v2" if self.use_v2_morph else "v1"),
            "n_tokens_analyzed": n_total,
            "n_non_lacuna_tokens": n_non_gap,
            "tier_counts": dict(tier_counts),
            "tier_fractions_non_lacuna": {
                tier: round(sum(1 for a in analyses if a.tier == tier and a.token_canonical != LACUNA_BARRIER) / max(1, n_non_gap), 4)
                for tier in ("Tier A", "Tier B", "Tier C", "Tier D")
            },
            "tokens": [asdict(a) for a in analyses],
        }
        if include_clauses:
            clauses = self.translate_sov_clauses(analyses)
            # Optional EXP28 Napatan narrative zone tagging for royal stelae
            zone_blocks = None
            if rem_id_for_zones:
                zp = PROCESSED_DIR / "exp28_napatan_alignment.json"
                if zp.exists():
                    zdata = json.loads(zp.read_text(encoding="utf-8"))
                    zone_blocks = zdata.get("stela_block_zones", {}).get(rem_id_for_zones)
            if zone_blocks:
                # Track clean-token offset of each clause to assign its EXP28 Napatan block motif
                clean_cursor = 0
                for cl in clauses:
                    matched_zone = zone_blocks[-1]["napatan_aligned_motif"]
                    matched_block = zone_blocks[-1]["block"]
                    for zb in zone_blocks:
                        if zb["token_start"] <= clean_cursor < zb["token_end"]:
                            matched_zone = zb["napatan_aligned_motif"]
                            matched_block = zb["block"]
                            break
                    cl["napatan_block"] = matched_block
                    cl["napatan_zone"] = matched_zone
                    clean_cursor += cl["n_tokens"]
                payload["napatan_zones_attached"] = True
            payload["sov_clauses"] = clauses
        return payload

    def format_markdown(self, title: str, result: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None) -> str:
        lines = [f"## {title}"]
        if metadata:
            meta_str = " | ".join(f"**{k}:** {v}" for k, v in metadata.items())
            lines.append(meta_str)
        tc = result["tier_counts"]
        lines.append(
            f"**Mode:** `{'strict_blind' if result['strict_blind'] else 'standard'}` (`{result['reader_version']}`) | "
            f"**Tokens:** {result['n_tokens_analyzed']} ({result['n_non_lacuna_tokens']} non-lacuna) | "
            f"**Tier A:** {tc.get('Tier A', 0)} | **Tier B:** {tc.get('Tier B', 0)} | "
            f"**Tier C:** {tc.get('Tier C', 0)} | **Tier D:** {tc.get('Tier D', 0)}"
        )
        lines.append("")
        if "sov_clauses" in result:
            lines.append("### Clause-by-Clause SOV Reading")
            if result.get("napatan_zones_attached"):
                lines.append("> *Note: Napatan discourse zone tags reflect `EXP28` thematic alignment (`macro cos = 0.77–0.84`; linear block-order DTW is non-significant at `BH q > 0.05` and used strictly as structural scaffolding, never as lexical proof).*")
            last_block = None
            for cl in result["sov_clauses"]:
                if "napatan_block" in cl and cl["napatan_block"] != last_block:
                    last_block = cl["napatan_block"]
                    lines.append(f"\n#### Block {last_block + 1}/8 — Napatan Thematic Zone: `{cl['napatan_zone']}`")
                lines.append(f"- **Clause {cl['clause_index']}** (`{100*cl['resolved_share']:.0f}%` anchored): `{cl['meroitic']}`")
                lines.append(f"  - Unicode: `{cl['unicode_cursive']}`")
                lines.append(f"  - Reading: {cl['sov_gloss']}")
            lines.append("")
        lines.append("| # | Meroitic Cursive (`U+109A0`) | Transliteration | Morphology | Interlinear Gloss | Tier |")
        lines.append("|---:|---|---|---|---|---|")
        for tok in result["tokens"]:
            parts = tok["prefixes"] + [canonical_to_scholarly(tok["stem"])] + tok["suffixes"]
            morph = "-".join(parts) if (tok["prefixes"] or tok["suffixes"]) else canonical_to_scholarly(tok["stem"])
            lines.append(
                f"| {tok['index'] + 1} | `{tok['unicode_cursive']}` | `{tok['token_scholarly']}` | `{morph}` | {tok['gloss']} | `{tok['tier']}` |"
            )
        lines.append("")
        return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic Meroitic Interlinear Reader & SOV Translator CLI v5")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--rem", help="Inscription ID in meroitic_corpus.json (e.g. 'REM 1003', 'REM 1044', 'REM 0094')")
    group.add_argument("--text", help="Raw canonical/Hintze Meroitic text to parse")
    parser.add_argument("--witness", choices=("primary", "fhn"), default="primary", help="Use FHN multi-witness for REM 1003/0094")
    parser.add_argument("--max-tokens", type=int, default=40, help="Maximum tokens to display (0 = entire inscription, default: 40)")
    parser.add_argument("--strict-blind", action="store_true", help="Quarantine all Tier B corroborated/discovery candidates")
    parser.add_argument("--translate", action="store_true", help="Include clause-by-clause SOV English reading")
    parser.add_argument("--napatan-zones", action="store_true", help="Attach EXP28 Napatan thematic zone headers to royal stelae clauses")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args(argv)

    reader = MeroiticInterlinearReader(strict_blind=args.strict_blind)
    meta = None
    rem_id_zones = None
    if args.rem:
        corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
        matches = [ins for ins in corpus["inscriptions"] if ins["id"].lower() == args.rem.lower()]
        if not matches:
            print(f"Error: Inscription '{args.rem}' not found in corpus.", file=sys.stderr)
            return 2
        ins = matches[0]
        tokens = ins["tokens"]
        witness_lbl = "primary (Griffith/canonical)"
        if args.witness == "fhn":
            mw_path = PROCESSED_DIR / "exp17_multi_witness_royal.json"
            if mw_path.exists():
                mw = json.loads(mw_path.read_text(encoding="utf-8"))
                if ins["id"] in mw:
                    tokens = mw[ins["id"]]["tokens"]
                    witness_lbl = f"FHN modern witness ({mw[ins['id']]['n_clean_tokens']} clean tokens)"
        title = f"{ins['id']} ({ins['site_group']}, {ins['genre']})"
        meta = {"Site": ins["site_group"], "Witness": witness_lbl, "Total Clean Tokens": len([t for t in tokens if t != LACUNA_BARRIER])}
        if args.napatan_zones:
            rem_id_zones = ins["id"]
    else:
        tokens = tokenize_with_barriers(args.text, convention="fhn")
        title = "Custom Meroitic Passage"

    res = reader.analyze_tokens(
        tokens,
        max_tokens=(None if args.max_tokens == 0 else args.max_tokens),
        include_clauses=args.translate,
        rem_id_for_zones=rem_id_zones,
    )
    if args.format == "json":
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(reader.format_markdown(title, res, meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
