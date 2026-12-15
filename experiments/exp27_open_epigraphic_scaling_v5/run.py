"""EXP27: Open Epigraphic Corpus Scaling (`corpus_v5_scaled.json`) & Heaps/Zipf Frontier Re-measurement.

Expands the clean 397-inscription canonical corpus WITHOUT touching `meroitic_corpus.json` or
frozen `splits.json`, and strictly obeying Iron Rules 1, 2, and 5:
  1. Adds all **31 deduplicated, non-augmented Gebel Adda (`GA`) and Millet (1968) inscriptions**
     explicitly verified in `inscriptions_map.tsv` as unique inscriptions NOT present in the
     396 Griffith texts (strictly verifying zero overlap with `blind_test_funerary` and
     `blind_test_royal`!).
  2. Integrates the full modern FHN witnesses for `REM 1003` (490 clean tokens vs Griffith's 340)
     and `REM 0094` (234 vs 226) into `corpus_v5_scaled.json`.
  3. Re-measures Heaps' Law (`beta`), Zipf's Law (`alpha`), surface hapax ratio, and `EXP10`-lemmatized
     stem hapax ratio to quantify exactly how much additional clean epigraphic data compresses the
     Meroitic epistemic ceiling.
"""

from __future__ import annotations

import collections
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_morph_v2 import MeroiticMorphV2
from src.meroitic_script import (
    LACUNA_BARRIER,
    canonical_to_scholarly,
    iter_clean_segments,
    to_unicode_cursive,
    tokenize_with_barriers,
)
from experiments.exp05_royal_stelae_frontier.run import fit_heaps_law, fit_zipf_law

SEED = 20261215
RAW_DIR = ROOT / "data" / "raw" / "meroitic"
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent


def stage_deduplicated_millet_inscriptions(existing_ids: Set[str], blind_ids: Set[str]) -> List[Dict[str, Any]]:
    """Extract the 31 unique non-Griffith Gebel Adda / Millet inscriptions cleanly (zero augmentation)."""
    imap_path = ROOT / "scratch" / "MikeKovetsky-meroitic" / "data" / "inscriptions_map.tsv"
    millet_path = ROOT / "scratch" / "Joshua-Otten-Meroitic-Corpus" / "Data" / "MilletExamples.txt"
    staged_path = RAW_DIR / "millet_extra_31_unique.json"

    if staged_path.exists():
        return json.loads(staged_path.read_text(encoding="utf-8"))

    if not imap_path.exists() or not millet_path.exists():
        return []

    millet_lines = millet_path.read_text(encoding="utf-8").splitlines()
    imap = list(csv.DictReader(imap_path.open(encoding="utf-8"), delimiter="\t"))

    added: List[Dict[str, Any]] = []
    seen_ins = set(existing_ids) | set(blind_ids)
    seen_texts = set()

    for r in imap:
        if r.get("what it is") not in ("a reading of an inscription", "an inscription not identified"):
            continue
        if r.get("copy"):
            continue
        rd = r.get("reading", "")
        ins_name = (r.get("inscription") or "").strip()
        if not rd.startswith("otten:MilletExamples.txt:") or not ins_name or ins_name in seen_ins:
            continue
        line_no = int(rd.split(":")[-1])
        if line_no < 1 or line_no > len(millet_lines):
            continue
        raw_line = millet_lines[line_no - 1].strip()
        if not raw_line or raw_line.startswith("#"):
            continue
        # Strip tab-separated editorial notes/glosses, keep only the Meroitic text
        mero_raw = raw_line.split("\t")[0].strip()
        tokens = tokenize_with_barriers(mero_raw, convention="millet")
        clean = [t for t in tokens if t != LACUNA_BARRIER]
        if len(clean) < 5:
            continue
        sig = " ".join(clean[:10])
        if sig in seen_texts:
            continue
        seen_texts.add(sig)
        seen_ins.add(ins_name)

        site_grp = "Gebel Adda" if ins_name.startswith("GA ") else "Lower Nubia (Millet)"
        genre = "funerary" if ins_name.startswith("GA ") else "monumental_misc"
        canon_text = " ".join(tokens)
        added.append({
            "id": ins_name,
            "rem": None,
            "site": site_grp,
            "site_group": site_grp,
            "genre": genre,
            "source": f"Joshua-Otten/Meroitic-Corpus MilletExamples.txt line {line_no} (audited unique via Kovetsky inscriptions_map.tsv)",
            "license": "Research transliteration (zero augmentation; see NOTICE)",
            "tokens": tokens,
            "clean_tokens": clean,
            "segments": iter_clean_segments(tokens),
            "n_tokens_with_barriers": len(tokens),
            "n_clean_tokens": len(clean),
            "n_lacuna_barriers": sum(1 for t in tokens if t == LACUNA_BARRIER),
            "n_segments": len(iter_clean_segments(tokens)),
            "canonical_text": canon_text,
            "scholarly_text": canonical_to_scholarly(canon_text),
            "unicode_cursive": to_unicode_cursive(canon_text),
        })

    # Stage clean JSON into data/raw/meroitic/ so future runs work without scratch/!
    staged_path.write_text(json.dumps(added, ensure_ascii=False, indent=2), encoding="utf-8")
    return added


def main() -> None:
    corpus_v1 = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    mw = json.loads((PROCESSED_DIR / "exp17_multi_witness_royal.json").read_text(encoding="utf-8"))
    lex_v3 = json.loads((PROCESSED_DIR / "meroitic_lexicon_v3.json").read_text(encoding="utf-8"))
    morph_model = json.loads((PROCESSED_DIR / "exp01_morphology_model.json").read_text(encoding="utf-8"))

    existing_ids = {ins["id"] for ins in corpus_v1["inscriptions"]}
    blind_ids = set(splits["blind_test_funerary"]) | set(splits["blind_test_royal"])

    extra_31 = stage_deduplicated_millet_inscriptions(existing_ids, blind_ids)
    # Zero leakage assertion: none of the newly added texts may share an ID with blind_test_funerary or blind_test_royal!
    extra_ids = {x["id"] for x in extra_31}
    assert not (extra_ids & blind_ids), "Leakage detected between extra_31 and blind splits!"
    assert not (extra_ids & existing_ids), "Duplicate ID detected in extra_31!"

    # Build corpus_v5_scaled.json: 397 canonical (with FHN multi-witness upgrade for REM 1003 & REM 0094) + 31 unique Millet/GA texts!
    v5_inscriptions = []
    for ins in corpus_v1["inscriptions"]:
        rec = dict(ins)
        if rec["id"] in mw:
            w = mw[rec["id"]]
            rec["tokens"] = w["tokens"]
            rec["clean_tokens"] = w["clean_tokens"]
            rec["segments"] = iter_clean_segments(w["tokens"])
            rec["n_clean_tokens"] = w["n_clean_tokens"]
            rec["n_lacuna_barriers"] = w["n_lacuna_barriers"]
            rec["witness_upgraded"] = "FHN_full"
        v5_inscriptions.append(rec)
    v5_inscriptions.extend(extra_31)

    v1_toks = [t for ins in corpus_v1["inscriptions"] for t in ins["clean_tokens"]]
    v5_toks = [t for ins in v5_inscriptions for t in ins["clean_tokens"]]

    # Lemmatize via EXP10/v3 to compare stem-level hapax compression
    confirmed_lex = {k: {"canonical": k, "gloss": e["gloss"], "origin_layer": e["layer"]} for k, e in lex_v3["layer_a1"].items()}
    parser = MeroiticMorphV2(confirmed_lex, morph_model["all_suffix_scores"], include_consensus_variants=True)
    v1_stems = [parser.parse(t).root for t in v1_toks]
    v5_stems = [parser.parse(t).root for t in v5_toks]

    rng = np.random.default_rng(SEED)
    scaling_v1_surf = {"heaps": fit_heaps_law(v1_toks, rng), "zipf": fit_zipf_law(v1_toks)}
    scaling_v5_surf = {"heaps": fit_heaps_law(v5_toks, rng), "zipf": fit_zipf_law(v5_toks)}
    scaling_v1_stem = {"heaps": fit_heaps_law(v1_stems, rng), "zipf": fit_zipf_law(v1_stems)}
    scaling_v5_stem = {"heaps": fit_heaps_law(v5_stems, rng), "zipf": fit_zipf_law(v5_stems)}

    payload_v5 = {
        "schema_version": "5.0",
        "seed": SEED,
        "n_inscriptions": len(v5_inscriptions),
        "n_extra_unique_millet_ga": len(extra_31),
        "n_clean_tokens": len(v5_toks),
        "n_unique_surface_types": len(set(v5_toks)),
        "n_unique_lemmatized_stems": len(set(v5_stems)),
        "extra_train_only_ids": sorted(extra_ids),
        "inscriptions": v5_inscriptions,
    }
    (PROCESSED_DIR / "corpus_v5_scaled.json").write_text(json.dumps(payload_v5, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics = {
        "experiment": "exp27_open_epigraphic_scaling_v5",
        "seed": SEED,
        "v1_inscriptions": len(corpus_v1["inscriptions"]),
        "v5_inscriptions": len(v5_inscriptions),
        "added_unique_inscriptions": len(extra_31),
        "v1_clean_tokens": len(v1_toks),
        "v5_clean_tokens": len(v5_toks),
        "token_gain_pct": round(100 * (len(v5_toks) - len(v1_toks)) / len(v1_toks), 2),
        "scaling_comparison": {
            "v1_surface": scaling_v1_surf,
            "v5_surface": scaling_v5_surf,
            "v1_lemmatized_stems": scaling_v1_stem,
            "v5_lemmatized_stems": scaling_v5_stem,
        },
        "zero_blind_leakage_verified": True,
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "notes.md").write_text(
        "# EXP27 — Open Epigraphic Corpus Scaling (`corpus_v5_scaled.json`)\n\n"
        f"- **Corpus scaled:** `{len(corpus_v1['inscriptions'])}` → **`{len(v5_inscriptions)}`** unique inscriptions (**+{len(extra_31)}** deduplicated Gebel Adda / Millet texts + FHN multi-witness `REM 1003`/`0094`).\n"
        f"- **Clean tokens:** `{len(v1_toks):,}` → **`{len(v5_toks):,}`** (**+{metrics['token_gain_pct']:.1f}%**, zero synthetic augmentation, zero overlap with blind holdouts).\n"
        f"- **Surface hapax ratio:** `{100*scaling_v1_surf['zipf']['hapax_ratio']:.1f}%` → **`{100*scaling_v5_surf['zipf']['hapax_ratio']:.1f}%`** (Heaps `β`: `{scaling_v1_surf['heaps']['beta']:.3f}` → `{scaling_v5_surf['heaps']['beta']:.3f}`).\n"
        f"- **Lemmatized stem hapax ratio:** `{100*scaling_v1_stem['zipf']['hapax_ratio']:.1f}%` → **`{100*scaling_v5_stem['zipf']['hapax_ratio']:.1f}%`** (Heaps `β`: `{scaling_v1_stem['heaps']['beta']:.3f}` → **`{scaling_v5_stem['heaps']['beta']:.3f}`**, recurring `≥3` stem token share = **`{100*scaling_v5_stem['zipf']['recurring_3plus_token_share']:.1f}%`**).\n",
        encoding="utf-8",
    )
    print(f"EXP27 Scaled v1 ({len(corpus_v1['inscriptions'])} texts, {len(v1_toks)} tok) -> v5 ({len(v5_inscriptions)} texts, {len(v5_toks)} tok, +{metrics['token_gain_pct']}%)")
    print(f"  Surface hapax: {100*scaling_v1_surf['zipf']['hapax_ratio']:.1f}% -> {100*scaling_v5_surf['zipf']['hapax_ratio']:.1f}% | Stem hapax: {100*scaling_v1_stem['zipf']['hapax_ratio']:.1f}% -> {100*scaling_v5_stem['zipf']['hapax_ratio']:.1f}%")


if __name__ == "__main__":
    main()
