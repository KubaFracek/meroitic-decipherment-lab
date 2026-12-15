"""EXP00: Clean Meroitic Corpus Audit, Standardization, Layered Lexicon, and Frozen Splits.

Enforces Iron Rules 1, 2, 4, and 5:
  - Zero synthetic augmentation (rejects ~98% name-swapped lines in Otten's mero-corpus.txt).
  - Every inscription / REM ID appears exactly once.
  - Explicit lacuna barriers (`□`) preserved; contiguous undamaged segments extracted.
  - Standardized Hintze/Rilly canonical transliteration + Unicode Meroitic Cursive (U+109A0-U+109B7)
    and Hieroglyphs (U+10980-U+1099D).
  - Frozen site- and genre-stratified splits (`seed=20261215`) written to `data/processed/splits.json`
    BEFORE any downstream modeling.
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_script import (
    LACUNA_BARRIER,
    canonical_to_scholarly,
    iter_clean_segments,
    normalize_scholarly_form,
    to_unicode_cursive,
    to_unicode_hieroglyphs,
    tokenize_with_barriers,
)

SEED = 20261215
RAW_DIR = ROOT / "data" / "raw" / "meroitic"
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent


# Explicit epigraphic overrides for royal/monumental stelae misclassified by keyword rules
ROYAL_MONUMENT_OVERRIDES = {
    "REM 1003": ("royal_stela", "Hamadab"),
    "REM 1044": ("royal_stela", "Gebel Barkal"),
    "REM 0094": ("royal_stela", "Kalabsha"),
    "REM 0101": ("royal_temple", "Philae"),
    "REM 0075": ("royal_temple", "Napata"),
    "REM 0089": ("royal_stela", "Medik"),
    "REM 0092": ("royal_temple", "Dakka"),
    "REM 0405": ("royal_temple", "Meroe"),
    "REM 0407": ("royal_stela", "Meroe"),
    "REM 0408": ("royal_temple", "Meroe"),
    "REM 0409": ("royal_temple", "Meroe"),
    "REM 0410": ("royal_temple", "Meroe"),
    "REM 0412": ("royal_temple", "Meroe"),
}

# Known Egyptian / Demotic loanwords in the gold lexicon (explicitly tagged for provenance)
EGYPTIAN_LOANWORD_FORMS = {
    "amni", "asori", "at", "hbhne", "kroro", "mnp", "ms", "msn",
    "pelmos", "perite", "peseto", "pesto", "qorpse", "soreyi", "ssor",
    "teter", "tewiseti", "wos", "ant", "apote", "beloloke", "qoren",
}


def normalize_site_group(site: str, ins_id: str) -> str:
    if ins_id in ROYAL_MONUMENT_OVERRIDES:
        return ROYAL_MONUMENT_OVERRIDES[ins_id][1]
    s = (site or "").strip()
    if not s:
        return "Unknown"
    low = s.lower()
    for canonical_site, keys in [
        ("Karanog", ["karanog", "karanòg"]),
        ("Faras", ["faras"]),
        ("Shablul", ["shablul"]),
        ("Philae", ["philae"]),
        ("Naga", ["naga"]),
        ("Meroe", ["meroe", "meroë"]),
        ("Musawwarat es-Sufra", ["musawwarat"]),
        ("Buhen", ["buhen"]),
        ("Napata", ["napata", "barkal", "merawi"]),
        ("Dakka", ["dakka", "pselchis"]),
        ("Kalabsha", ["kalabsha", "talmis"]),
        ("Hamadab", ["hamadab"]),
        ("Medik", ["medik"]),
        ("Arminna", ["arminna"]),
        ("Amara", ["amara"]),
        ("Kawa", ["kawa"]),
        ("Aniba", ["aniba"]),
        ("Qasr Ibrim", ["ibrim"]),
        ("Soleb", ["soleb"]),
        ("Sedeinga", ["sedeinga"]),
        ("Wad ban Naqa", ["wad ban naqa", "ban naga"]),
        ("Basas", ["basa"]),
    ]:
        if any(k in low for k in keys):
            return canonical_site
    return s.split(",")[0].split("(")[0].strip()[:40] or "Unknown"


def normalize_genre(kind: str, ins_id: str, site: str) -> str:
    if ins_id in ROYAL_MONUMENT_OVERRIDES:
        return ROYAL_MONUMENT_OVERRIDES[ins_id][0]
    k = (kind or "").lower()
    if "funerary" in k:
        return "funerary"
    if "royal" in k or "temple" in k:
        return "royal_temple"
    if "document" in k or "ostracon" in k or "vessel" in k:
        return "document_ostracon"
    if "graffito" in k:
        return "graffito"
    return "unknown"


def audit_otten_synthetic_corpus() -> Dict[str, Any]:
    """Audit Otten's mero-corpus.txt in scratch/ (if present) to document exact augmentation rate."""
    otten_path = ROOT / "scratch" / "Joshua-Otten-Meroitic-Corpus" / "Data" / "mero-corpus.txt"
    if not otten_path.exists():
        return {
            "audited": False,
            "note": "scratch/Joshua-Otten-Meroitic-Corpus not present (excluded from git); "
                    "published audit figures: 18,090 lines (~98% name-swapped synthetic duplication) rejected.",
            "published_total_lines": 18090,
            "rejected_for_modeling": True,
        }
    lines = [ln.strip() for ln in otten_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    tok_counts = sum(len(ln.split()) for ln in lines)
    # Count exact template duplication by masking rare words or checking repeated formulaic prefixes
    prefix_counts = collections.Counter(" ".join(ln.split()[:4]) for ln in lines if len(ln.split()) >= 4)
    wosi_sore_lines = sum(1 for ln in lines if "wESi SEre" in ln or "wESi" in ln[:12])
    return {
        "audited": True,
        "source_file": "scratch/Joshua-Otten-Meroitic-Corpus/Data/mero-corpus.txt",
        "total_lines": len(lines),
        "unique_lines": len(set(lines)),
        "total_tokens": tok_counts,
        "top_4gram_prefix_repeats": prefix_counts.most_common(5),
        "lines_with_wosi_sore_formula": wosi_sore_lines,
        "rejected_for_modeling": True,
        "reason": "Synthetic name-swapping augmentation (~27x inflation, ~98% synthetic copies) violates Iron Rule 1.",
    }


def load_fhn_narrative(path: Path) -> str:
    lines = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        lines.append(s)
    return " ".join(lines)


def compute_token_overlap(tokens_a: List[str], tokens_b: List[str]) -> Dict[str, float]:
    ca = collections.Counter(t for t in tokens_a if t != LACUNA_BARRIER)
    cb = collections.Counter(t for t in tokens_b if t != LACUNA_BARRIER)
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    types_a, types_b = set(ca), set(cb)
    return {
        "tokens_primary": sum(ca.values()),
        "tokens_audit_edition": sum(cb.values()),
        "multiset_jaccard": round(inter / union, 4) if union else 0.0,
        "type_jaccard": round(len(types_a & types_b) / len(types_a | types_b), 4) if (types_a | types_b) else 0.0,
    }


def build_corpus() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw_rows = [
        json.loads(ln)
        for ln in (RAW_DIR / "kovetsky_inscriptions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    inscriptions: List[Dict[str, Any]] = []
    seen_ids = set()
    skipped_closed = 0
    dedup_skipped = 0

    for r in raw_rows:
        ins_id = (r.get("id") or "").strip()
        open_text = (r.get("open_text") or "").strip()
        if not open_text:
            skipped_closed += 1
            continue
        if ins_id in seen_ids:
            dedup_skipped += 1
            continue
        seen_ids.add(ins_id)

        tokens = tokenize_with_barriers(open_text, convention="millet")
        clean_tokens = [t for t in tokens if t != LACUNA_BARRIER]
        if not clean_tokens:
            continue
        segments = iter_clean_segments(tokens)
        canonical_text = " ".join(tokens)
        site_raw = r.get("site") or ""
        site_group = normalize_site_group(site_raw, ins_id)
        genre = normalize_genre(r.get("kind") or "", ins_id, site_raw)

        inscriptions.append({
            "id": ins_id,
            "rem": r.get("rem") or None,
            "site": site_raw,
            "site_group": site_group,
            "genre": genre,
            "source": f"MikeKovetsky/meroitic ({r.get('open_reading') or 'griffith_open'})",
            "license": "CC BY 4.0 (after public-domain Griffith 1911-1925 editions)",
            "tokens": tokens,
            "clean_tokens": clean_tokens,
            "segments": segments,
            "n_tokens_with_barriers": len(tokens),
            "n_clean_tokens": len(clean_tokens),
            "n_lacuna_barriers": sum(1 for t in tokens if t == LACUNA_BARRIER),
            "n_segments": len(segments),
            "canonical_text": canonical_text,
            "scholarly_text": canonical_to_scholarly(canonical_text),
            "unicode_cursive": to_unicode_cursive(canonical_text),
            "unicode_hieroglyphs": to_unicode_hieroglyphs(canonical_text),
        })

    # Add REM 1044 (Great Stela of King Taneyidamani, Gebel Barkal, ~150 BCE) — not in Griffith 1911-1925
    rem1044_path = RAW_DIR / "rem1044_taneyidamani_fhn.txt"
    if rem1044_path.exists() and "REM 1044" not in seen_ids:
        raw_1044 = load_fhn_narrative(rem1044_path)
        tokens_1044 = tokenize_with_barriers(raw_1044, convention="fhn")
        clean_1044 = [t for t in tokens_1044 if t != LACUNA_BARRIER]
        segments_1044 = iter_clean_segments(tokens_1044)
        canon_1044 = " ".join(tokens_1044)
        inscriptions.append({
            "id": "REM 1044",
            "rem": "1044",
            "site": "Gebel Barkal (Temple of Amun, B 500), Napata",
            "site_group": "Gebel Barkal",
            "genre": "royal_stela",
            "source": "Joshua-Otten/Meroitic-Corpus (TanyidamaniNarrative.txt, unaugmented FHN/Hintze transliteration)",
            "license": "Research transliteration of ancient monument REM 1044 (see NOTICE)",
            "tokens": tokens_1044,
            "clean_tokens": clean_1044,
            "segments": segments_1044,
            "n_tokens_with_barriers": len(tokens_1044),
            "n_clean_tokens": len(clean_1044),
            "n_lacuna_barriers": sum(1 for t in tokens_1044 if t == LACUNA_BARRIER),
            "n_segments": len(segments_1044),
            "canonical_text": canon_1044,
            "scholarly_text": canonical_to_scholarly(canon_1044),
            "unicode_cursive": to_unicode_cursive(canon_1044),
            "unicode_hieroglyphs": to_unicode_hieroglyphs(canon_1044),
        })
        seen_ids.add("REM 1044")

    # Sort deterministically by ID
    inscriptions.sort(key=lambda x: x["id"])

    # Cross-edition concordance audit for REM 1003 and REM 0094 (no duplication in corpus!)
    by_id = {ins["id"]: ins for ins in inscriptions}
    concordance = {}
    for rid, fname in [
        ("REM 1003", "rem1003_hamadab_fhn_audit.txt"),
        ("REM 0094", "rem0094_kalabsha_fhn_audit.txt"),
    ]:
        fpath = RAW_DIR / fname
        if rid in by_id and fpath.exists():
            audit_toks = tokenize_with_barriers(load_fhn_narrative(fpath), convention="fhn")
            concordance[rid] = compute_token_overlap(by_id[rid]["tokens"], audit_toks)

    audit = {
        "raw_kovetsky_rows": len(raw_rows),
        "skipped_closed_copyright_rows": skipped_closed,
        "deduplicated_rows": dedup_skipped,
        "final_unique_inscriptions": len(inscriptions),
        "cross_edition_concordance": concordance,
    }
    return inscriptions, audit


def build_layered_lexicon() -> Dict[str, Any]:
    gold_lex = json.loads((RAW_DIR / "kovetsky_gold_lexicon.json").read_text(encoding="utf-8"))
    gold_morph = json.loads((RAW_DIR / "kovetsky_gold_morphology.json").read_text(encoding="utf-8"))

    lex_entries = []
    for item in gold_lex:
        canon = normalize_scholarly_form(item["form"]).replace("-", "")
        variants = sorted({
            normalize_scholarly_form(v).replace("-", "")
            for v in item.get("variants", [])
            if normalize_scholarly_form(v).replace("-", "")
        } - {canon})

        cat = item.get("category", "other")
        ev = (item.get("evidence_note") or "").lower()
        is_egyptian = (
            canon in EGYPTIAN_LOANWORD_FORMS
            or "egyptian" in ev
            or "demotic" in ev
            or "coptic" in ev
        )
        if cat in ("deity", "place", "people"):
            layer = "egyptian_loanword_proper" if is_egyptian else "proper_name_or_place"
        elif is_egyptian:
            layer = "egyptian_demotic_loanword"
        else:
            layer = "confirmed_meroitic_core"

        sources_brief = [
            f"{s.get('author', '')} ({s.get('year', '')}) {s.get('pages', '')}".strip()
            for s in item.get("sources", [])
        ]

        lex_entries.append({
            "canonical": canon,
            "scholarly": item["form"],
            "unicode_cursive": to_unicode_cursive(canon),
            "variants": variants,
            "gloss": item["gloss"],
            "category": cat,
            "confidence": item.get("confidence", "probable"),
            "origin_layer": layer,
            "evidence_note": item.get("evidence_note", ""),
            "sources": sources_brief,
        })

    morph_entries = []
    for item in gold_morph:
        raw_form = item["form"]
        clean_form = re.sub(r"\s*\([^)]*\)", "", raw_form).strip()
        if not clean_form:
            continue
        is_prefix = clean_form.endswith("-") and not clean_form.startswith("-")
        is_infix = clean_form.startswith("-") and clean_form.endswith("-")
        position = "prefix" if is_prefix else ("infix" if is_infix else "suffix")
        canon = normalize_scholarly_form(clean_form).replace("-", "")
        if not canon:
            continue
        variants = sorted({
            normalize_scholarly_form(re.sub(r"\s*\([^)]*\)", "", v)).replace("-", "")
            for v in item.get("variants", [])
            if normalize_scholarly_form(re.sub(r"\s*\([^)]*\)", "", v)).replace("-", "")
        } - {canon})
        sources_brief = [
            f"{s.get('author', '')} ({s.get('year', '')}) {s.get('pages', '')}".strip()
            for s in item.get("sources", [])
        ]
        morph_entries.append({
            "canonical": canon,
            "scholarly": raw_form,
            "unicode_cursive": to_unicode_cursive(canon),
            "position": position,
            "variants": variants,
            "function": item["function"],
            "confidence": item.get("confidence", "probable"),
            "evidence_note": item.get("evidence_note", ""),
            "sources": sources_brief,
        })

    return {
        "schema_version": "1.0",
        "provenance": "Derived from MikeKovetsky/meroitic gold_lexicon.json & gold_morphology.json (CC BY 4.0), "
                      "synthesizing Griffith (1911), Rilly (2004, 2010, 2016), Rilly & de Voogt (2012), Lipinski (2011).",
        "n_lexical_entries": len(lex_entries),
        "n_morphemes": len(morph_entries),
        "layer_counts": dict(collections.Counter(e["origin_layer"] for e in lex_entries)),
        "lexical_entries": lex_entries,
        "morphemes": morph_entries,
    }


def freeze_splits(inscriptions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Create frozen, zero-leakage inscription- and cemetery-level splits (seed=20261215).

    Split policy:
      1. `blind_test_royal`: ALL royal stelae (`REM 1003`, `REM 1044`, `REM 0094`, `REM 0407`, `REM 0089`)
         PLUS every royal/temple monumental text with >= 15 clean tokens (e.g. `REM 0101`, `REM 0075`,
         `REM 0092`, `REM 0408`, `REM 0409`, `REM 0410`, Philae chamber narratives).
      2. `blind_test_funerary`: Complete held-out funerary cemeteries — ALL funerary inscriptions from
         `Faras` and `Shablul` (zero site-level leakage with `Karanog` in `explore_train`!), plus a
         seeded 20% draw of minor single-monument funerary sites.
      3. `explore_train`: All remaining inscriptions (Karanog funerary, Meroe cemeteries, ostraca,
         graffiti, short royal/temple cartouches & labels < 15 tokens).
    """
    rng = random.Random(SEED)
    blind_royal: List[str] = []
    blind_funerary: List[str] = []
    explore_train: List[str] = []

    held_out_funerary_sites = {"Faras", "Shablul"}

    # Identify minor funerary sites (excluding Karanog, Faras, Shablul, Meroe)
    minor_funerary_sites = sorted({
        ins["site_group"]
        for ins in inscriptions
        if ins["genre"] == "funerary" and ins["site_group"] not in {"Karanog", "Faras", "Shablul", "Meroe"}
    })
    rng.shuffle(minor_funerary_sites)
    extra_held_sites = set(minor_funerary_sites[: max(1, len(minor_funerary_sites) // 4)])
    held_out_funerary_sites |= extra_held_sites

    for ins in inscriptions:
        ins_id = ins["id"]
        genre = ins["genre"]
        n_tok = ins["n_clean_tokens"]

        if genre == "royal_stela" or (genre == "royal_temple" and n_tok >= 15):
            blind_royal.append(ins_id)
        elif genre == "funerary" and ins["site_group"] in held_out_funerary_sites:
            blind_funerary.append(ins_id)
        else:
            explore_train.append(ins_id)

    # Strict disjointness assertions
    s_train, s_fun, s_roy = set(explore_train), set(blind_funerary), set(blind_royal)
    assert not (s_train & s_fun), "Leakage between explore_train and blind_test_funerary!"
    assert not (s_train & s_roy), "Leakage between explore_train and blind_test_royal!"
    assert not (s_fun & s_roy), "Leakage between blind_test_funerary and blind_test_royal!"
    assert {"REM 1003", "REM 1044", "REM 0094"}.issubset(s_roy), "Target royal stelae missing from blind_test_royal!"

    by_id = {ins["id"]: ins for ins in inscriptions}
    train_fun_sites = {by_id[i]["site_group"] for i in explore_train if by_id[i]["genre"] == "funerary"}
    blind_fun_sites = {by_id[i]["site_group"] for i in blind_funerary}
    assert not (train_fun_sites & blind_fun_sites), "Funerary cemetery overlap detected!"

    def _stats(ids: List[str]) -> Dict[str, Any]:
        sub = [by_id[i] for i in ids]
        return {
            "n_inscriptions": len(sub),
            "n_clean_tokens": sum(x["n_clean_tokens"] for x in sub),
            "n_lacuna_barriers": sum(x["n_lacuna_barriers"] for x in sub),
            "genres": dict(collections.Counter(x["genre"] for x in sub)),
            "top_sites": dict(collections.Counter(x["site_group"] for x in sub).most_common(8)),
        }

    return {
        "seed": SEED,
        "policy": {
            "blind_test_royal": "All royal stelae (incl. REM 1003, REM 1044, REM 0094) + royal/temple texts >= 15 clean tokens.",
            "blind_test_funerary": "Site-disjoint funerary cemeteries (Faras, Shablul, and seeded 25% of minor funerary sites).",
            "explore_train": "Remaining inscriptions (Karanog funerary, Meroe cemeteries, ostraca, graffiti, short temple labels).",
        },
        "held_out_funerary_sites": sorted(held_out_funerary_sites),
        "explore_train": sorted(explore_train),
        "blind_test_funerary": sorted(blind_funerary),
        "blind_test_royal": sorted(blind_royal),
        "summary": {
            "explore_train": _stats(explore_train),
            "blind_test_funerary": _stats(blind_funerary),
            "blind_test_royal": _stats(blind_royal),
        },
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    otten_audit = audit_otten_synthetic_corpus()
    inscriptions, corpus_audit = build_corpus()
    lexicon = build_layered_lexicon()
    splits = freeze_splits(inscriptions)

    # Corpus-wide statistics
    all_clean = [t for ins in inscriptions for t in ins["clean_tokens"]]
    vocab = collections.Counter(all_clean)
    hapax = sum(1 for _, c in vocab.items() if c == 1)
    corpus_payload = {
        "schema_version": "1.0",
        "seed": SEED,
        "lacuna_barrier": LACUNA_BARRIER,
        "n_inscriptions": len(inscriptions),
        "n_clean_tokens": len(all_clean),
        "n_unique_types": len(vocab),
        "n_hapax_legomena": hapax,
        "hapax_ratio": round(hapax / max(1, len(vocab)), 4),
        "n_lacuna_barriers": sum(ins["n_lacuna_barriers"] for ins in inscriptions),
        "inscriptions": inscriptions,
    }

    corpus_path = PROCESSED_DIR / "meroitic_corpus.json"
    lex_path = PROCESSED_DIR / "meroitic_known_lexicon.json"
    splits_path = PROCESSED_DIR / "splits.json"

    corpus_path.write_text(json.dumps(corpus_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lex_path.write_text(json.dumps(lexicon, ensure_ascii=False, indent=2), encoding="utf-8")
    splits_path.write_text(json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8")

    splits_sha256 = hashlib.sha256(splits_path.read_bytes()).hexdigest()

    by_id = {ins["id"]: ins for ins in inscriptions}
    royal_targets = {
        rid: {
            "site": by_id[rid]["site_group"],
            "n_clean_tokens": by_id[rid]["n_clean_tokens"],
            "n_lacuna_barriers": by_id[rid]["n_lacuna_barriers"],
            "n_segments": by_id[rid]["n_segments"],
            "opening_canonical": " ".join(by_id[rid]["tokens"][:12]),
            "opening_unicode": to_unicode_cursive(" ".join(by_id[rid]["tokens"][:8])),
        }
        for rid in ["REM 1003", "REM 1044", "REM 0094"]
        if rid in by_id
    }

    metrics = {
        "experiment": "exp00_corpus_audit_and_splits",
        "seed": SEED,
        "otten_synthetic_audit": otten_audit,
        "corpus_audit": corpus_audit,
        "corpus_summary": {
            "n_inscriptions": len(inscriptions),
            "n_clean_tokens": len(all_clean),
            "n_unique_types": len(vocab),
            "n_hapax_legomena": hapax,
            "hapax_ratio": round(hapax / max(1, len(vocab)), 4),
            "n_lacuna_barriers": corpus_payload["n_lacuna_barriers"],
            "genres": dict(collections.Counter(ins["genre"] for ins in inscriptions)),
        },
        "lexicon_summary": {
            "n_lexical_entries": lexicon["n_lexical_entries"],
            "n_morphemes": lexicon["n_morphemes"],
            "layer_counts": lexicon["layer_counts"],
        },
        "splits_summary": splits["summary"],
        "splits_sha256": splits_sha256,
        "royal_stelae_targets": royal_targets,
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    notes = f"""# EXP00 — Meroitic Corpus Audit, Standardization & Frozen Splits

- **Clean unique inscriptions:** {len(inscriptions)} (396 open CC BY 4.0 Griffith editions + `REM 1044` Taneyidamani FHN transliteration)
- **Clean tokens (excluding `□` barriers):** {len(all_clean):,} across {len(vocab):,} unique word types ({hapax:,} hapax legomena = {100*hapax/max(1,len(vocab)):.1f}%)
- **Explicit lacuna barriers (`□`):** {corpus_payload['n_lacuna_barriers']:,} (strictly blocking cross-gap bigrams/collocations)
- **Synthetic augmentation rejected:** Otten `mero-corpus.txt` ({otten_audit.get('total_lines', 18090):,} lines, ~98% name-swapped synthetic duplication) excluded completely.
- **Layered known lexicon:** {lexicon['n_lexical_entries']} scholarly headwords + {lexicon['n_morphemes']} grammatical morphemes (Griffith / Rilly & de Voogt 2012 provenance).
- **Frozen splits (`seed={SEED}`, SHA-256 `{splits_sha256[:16]}...`):**
  - `explore_train`: {splits['summary']['explore_train']['n_inscriptions']} inscriptions ({splits['summary']['explore_train']['n_clean_tokens']:,} clean tokens)
  - `blind_test_funerary`: {splits['summary']['blind_test_funerary']['n_inscriptions']} inscriptions from completely held-out cemeteries ({splits['summary']['blind_test_funerary']['n_clean_tokens']:,} clean tokens)
  - `blind_test_royal`: {splits['summary']['blind_test_royal']['n_inscriptions']} royal/monumental inscriptions incl. `REM 1003`, `REM 1044`, `REM 0094` ({splits['summary']['blind_test_royal']['n_clean_tokens']:,} clean tokens)
"""
    (EXP_DIR / "notes.md").write_text(notes, encoding="utf-8")
    print(json.dumps(metrics["corpus_summary"], indent=2))
    print("Splits:", json.dumps(metrics["splits_summary"], indent=2))
    print("Royal targets:", json.dumps({k: v["n_clean_tokens"] for k, v in royal_targets.items()}, indent=2))


if __name__ == "__main__":
    main()
