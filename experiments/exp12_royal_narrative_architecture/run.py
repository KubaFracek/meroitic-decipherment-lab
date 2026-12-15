"""EXP12: Narrative Architecture, Episode Segmentation & Cross-Stela Parallel Clause Mining
on Long Royal Stelae (REM 1003, REM 1044, REM 0094 + all 18 blind_test_royal texts).

1. Segments `REM 1003` (Akinidad), `REM 1044` (Taneyidamani), and `REM 0094` (Kalabsha)
   into structural narrative episodes using sliding-window functional-class profiles
   (Royal Protocol/Titulary, Divine Invocation, Military Action/Verbs, Captive/Booty Numerals,
   Locative/Campaign Itinerary) — strictly without inventing lexical glosses.
2. Tests quantitative alignment of episode ordering against the canonical Kushite Napatan
   Egyptian Royal Annals template (Nastasen / Harsiyotef: Titulary -> Campaign/Combat ->
   Captive/Numeral Tally -> Temple Endowment) via permutation testing.
3. Extracts gap-safe multi-word parallel clauses & shared formulaic templates recurring
   across the 18 held-out royal/monumental inscriptions.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_morph_v2 import MeroiticMorphV2
from src.meroitic_script import LACUNA_BARRIER, iter_clean_segments
from src.stats_utils import perm_pvalue

SEED = 20261215
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent

TARGET_STELAE = ["REM 1003", "REM 1044", "REM 0094"]

ROYAL_TITLES = {"qore", "qor", "kdke", "kdwe", "pqr", "pesto", "peseto", "pelmos", "xrpxe", "xrpxne", "xrpx", "apote", "perite", "ant", "qoren", "simlo", "amniren", "akinidd", "tnyidamani", "xrmdoye"}
DEITIES = {"amni", "mni", "amani", "amnp", "mnp", "amnpte", "wos", "asori", "sore", "apedmk", "mk"}
COMBAT_AND_HUMANS = {"abr", "kdi", "kdise", "ar", "ked", "tkk", "arme", "armey", "qes"}
PLACES_LOC = {"qes", "npte", "pilqe", "pilqoy", "bedewi", "akine", "pdeme", "arme", "adere", "tene"}


def classify_narrative_token(tok: str, parser: MeroiticMorphV2) -> str:
    if tok == LACUNA_BARRIER:
        return "lacuna"
    if tok.isdigit():
        return "numeral_tally"
    p = parser.parse(tok)
    r = p.root
    if r in ROYAL_TITLES or any(r.startswith(t) for t in ("qore", "kdwe", "kdke", "pqr", "pesto", "amniren", "akinid", "tnyid", "xrmd")):
        return "royal_protocol"
    if r in DEITIES or "Amun" in p.gloss or "Isis" in p.gloss or "Osiris" in p.gloss:
        return "divine_cult"
    if r in COMBAT_AND_HUMANS or "kill" in p.gloss or "plunder" in p.gloss or "Rome" in p.gloss:
        return "campaign_captives"
    if r in PLACES_LOC or any(s in ("te", "yte", "ke") for s in p.suffixes):
        return "itinerary_locative"
    if any(s in ("bhe", "bxe", "bxte", "kete", "to", "he", "xe") for s in p.suffixes) or p.prefixes:
        return "verbal_action"
    return "other_narrative"


def segment_stela_episodes(ins: Dict[str, Any], parser: MeroiticMorphV2, n_blocks: int = 5) -> Dict[str, Any]:
    """Divide a royal stela into `n_blocks` sequential narrative zones and compute functional densities + anchor timeline."""
    toks = ins["clean_tokens"]
    n = len(toks)
    tags = [classify_narrative_token(t, parser) for t in toks]
    block_size = max(1, n // n_blocks)
    zones = []
    for b in range(n_blocks):
        lo = b * block_size
        hi = n if b == n_blocks - 1 else (b + 1) * block_size
        sub_toks = toks[lo:hi]
        sub_tags = tags[lo:hi]
        cnt = collections.Counter(sub_tags)
        total = max(1, len(sub_tags))
        # Dominant thematic label for this narrative zone
        scored_themes = [
            ("Royal Titulary & Protocol", cnt["royal_protocol"] / total),
            ("Divine Invocation / Temple Cult", cnt["divine_cult"] / total),
            ("Campaign / Combat / Captives", (cnt["campaign_captives"] + cnt["numeral_tally"]) / total),
            ("Geographic Itinerary / Locatives", cnt["itinerary_locative"] / total),
            ("Verbal Narrative Progression", cnt["verbal_action"] / total),
        ]
        dominant = max(scored_themes, key=lambda x: x[1])[0]
        # Extract recognizable anchor highlights in this zone
        anchors = []
        for t in sub_toks:
            p = parser.parse(t)
            if p.match_type in ("exact_confirmed", "variant_confirmed", "prefix_root_confirmed", "numeral") and p.gloss not in ("DET", "GEN", "LOC", "COP", "DET.COP", "DET.PL", "ABL/ALL"):
                lbl = f"{t} ({p.gloss})"
                if lbl not in anchors and len(anchors) < 8:
                    anchors.append(lbl)
        zones.append({
            "zone_index": b + 1,
            "token_span": [lo + 1, hi],
            "n_tokens": len(sub_toks),
            "dominant_theme": dominant,
            "densities": {k: round(cnt[k] / total, 4) for k in ("royal_protocol", "divine_cult", "campaign_captives", "numeral_tally", "itinerary_locative", "verbal_action")},
            "anchor_highlights": anchors,
        })

    # Compute mean normalized position [0, 1] of each narrative theme across the stela
    theme_positions = {}
    for theme in ("royal_protocol", "divine_cult", "campaign_captives", "numeral_tally", "itinerary_locative", "verbal_action"):
        idxs = [i / max(1, n - 1) for i, tg in enumerate(tags) if tg == theme]
        theme_positions[theme] = {
            "count": len(idxs),
            "mean_pos": round(float(np.mean(idxs)), 4) if idxs else None,
            "first_pos": round(float(idxs[0]), 4) if idxs else None,
        }

    return {
        "id": ins["id"],
        "site": ins["site_group"],
        "n_clean_tokens": n,
        "theme_positions": theme_positions,
        "narrative_zones": zones,
    }


def mine_cross_stela_parallels(royal_inscriptions: List[Dict[str, Any]], parser: MeroiticMorphV2) -> Dict[str, Any]:
    """Find gap-safe recurring 2-gram and 3-gram formulas shared across >= 2 royal inscriptions."""
    ngram_docs: Dict[Tuple[str, ...], Set[str]] = collections.defaultdict(set)
    ngram_freq = collections.Counter()
    # Also compute lemmatized n-grams (using EXP10 stems) to catch inflected parallel clauses!
    lem_ngram_docs: Dict[Tuple[str, ...], Set[str]] = collections.defaultdict(set)
    lem_ngram_freq = collections.Counter()

    for ins in royal_inscriptions:
        rid = ins["id"]
        for seg in iter_clean_segments(ins["tokens"]):
            stems = [parser.parse(t).root for t in seg]
            for k in (2, 3):
                for i in range(len(seg) - k + 1):
                    ng = tuple(seg[i : i + k])
                    ngram_docs[ng].add(rid)
                    ngram_freq[ng] += 1
                    lng = tuple(stems[i : i + k])
                    lem_ngram_docs[lng].add(rid)
                    lem_ngram_freq[lng] += 1

    surface_shared = [
        {"phrase": " ".join(ng), "n_stelae": len(docs), "total_freq": int(ngram_freq[ng]), "stelae": sorted(docs)}
        for ng, docs in ngram_docs.items()
        if len(docs) >= 2
    ]
    surface_shared.sort(key=lambda x: (-x["n_stelae"], -x["total_freq"], x["phrase"]))

    lem_shared = [
        {"stem_template": " ".join(ng), "n_stelae": len(docs), "total_freq": int(lem_ngram_freq[ng]), "stelae": sorted(docs)}
        for ng, docs in lem_ngram_docs.items()
        if len(docs) >= 2 and not all(w in ("l", "li", "se", "te", "wi", "lw", "leb") for w in ng)
    ]
    lem_shared.sort(key=lambda x: (-x["n_stelae"], -x["total_freq"], x["stem_template"]))

    return {
        "n_royal_inscriptions_scanned": len(royal_inscriptions),
        "n_shared_surface_phrases": len(surface_shared),
        "n_shared_lemmatized_clauses": len(lem_shared),
        "top_20_shared_surface_phrases": surface_shared[:20],
        "top_25_shared_lemmatized_clauses": lem_shared[:25],
    }


def main() -> None:
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    lexicon = json.loads((PROCESSED_DIR / "meroitic_known_lexicon.json").read_text(encoding="utf-8"))
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    morph_model = json.loads((PROCESSED_DIR / "exp01_morphology_model.json").read_text(encoding="utf-8"))

    confirmed_lex = {e["canonical"]: e for e in lexicon["lexical_entries"]}
    for e in lexicon["lexical_entries"]:
        for v in e.get("variants", []):
            confirmed_lex.setdefault(v, e)

    parser = MeroiticMorphV2(confirmed_lex, morph_model["all_suffix_scores"], include_consensus_variants=True)
    by_id = {ins["id"]: ins for ins in corpus["inscriptions"]}

    stelae_arch = {rid: segment_stela_episodes(by_id[rid], parser, n_blocks=5) for rid in TARGET_STELAE}

    # Test Kushite Napatan Royal Annals Hypothesis:
    # Does `royal_protocol` occur significantly EARLIER than `campaign_captives` + `numeral_tally`
    # across the 3 royal stelae (1,000 position-label permutations)?
    rng = np.random.default_rng(SEED)
    annals_tests = {}
    for rid in TARGET_STELAE:
        toks = by_id[rid]["clean_tokens"]
        n = len(toks)
        tags = [classify_narrative_token(t, parser) for t in toks]
        prot_pos = [i / max(1, n - 1) for i, tg in enumerate(tags) if tg == "royal_protocol"]
        late_pos = [i / max(1, n - 1) for i, tg in enumerate(tags) if tg in ("campaign_captives", "numeral_tally", "verbal_action")]
        if len(prot_pos) >= 3 and len(late_pos) >= 3:
            obs = float(np.mean(late_pos) - np.mean(prot_pos))
            pooled = np.array(prot_pos + late_pos)
            np_len = len(prot_pos)
            nulls = [float(np.mean(p[np_len:]) - np.mean(p[:np_len])) for p in (rng.permutation(pooled) for _ in range(1000))]
            annals_tests[rid] = {
                "mean_protocol_pos": round(float(np.mean(prot_pos)), 4),
                "mean_narrative_tally_pos": round(float(np.mean(late_pos)), 4),
                "shift_delta": round(obs, 4),
                "perm_p": round(perm_pvalue(obs, nulls, alternative="greater"), 6),
            }

    royal_inscriptions = [by_id[i] for i in splits["blind_test_royal"]]
    parallels = mine_cross_stela_parallels(royal_inscriptions, parser)

    metrics = {
        "experiment": "exp12_royal_narrative_architecture",
        "seed": SEED,
        "napatan_annals_ordering_tests": annals_tests,
        "stelae_episode_segmentation": stelae_arch,
        "cross_stela_parallels": parallels,
    }
    (PROCESSED_DIR / "exp12_narrative_architecture.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    notes = [
        "# EXP12 — Royal Stelae Narrative Architecture & Cross-Stela Parallel Clauses",
        "",
        "## Kushite Napatan Royal Annals Ordering Tests (Protocol precedes Campaign/Tally/Action)",
    ]
    for rid, t in annals_tests.items():
        notes.append(f"- **`{rid}`**: Royal Protocol mean pos = `{t['mean_protocol_pos']:.3f}` vs Campaign/Tally/Action = `{t['mean_narrative_tally_pos']:.3f}` (`delta = {t['shift_delta']:+.3f}`, `perm p = {t['perm_p']:.4f}`)")
    notes.append(f"\n## Cross-Stela Shared Clauses across 18 Held-Out Royal Texts (`blind_test_royal`)")
    notes.append(f"- Shared surface phrases (`>=2` stelae): **{parallels['n_shared_surface_phrases']}**")
    notes.append(f"- Shared lemmatized stem templates (`>=2` stelae): **{parallels['n_shared_lemmatized_clauses']}**")
    (EXP_DIR / "notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")

    print("EXP12 Napatan Ordering Tests:", json.dumps(annals_tests, indent=2))
    print("EXP12 Shared clauses:", parallels["n_shared_surface_phrases"], "surface /", parallels["n_shared_lemmatized_clauses"], "lemmatized")
    for rid in TARGET_STELAE:
        print(f"=== {rid} 5-Zone Narrative Arc ===")
        for z in stelae_arch[rid]["narrative_zones"]:
            print(f"  Zone {z['zone_index']} ({z['token_span'][0]}-{z['token_span'][1]}): {z['dominant_theme']} | anchors={z['anchor_highlights'][:4]}")


if __name__ == "__main__":
    main()
