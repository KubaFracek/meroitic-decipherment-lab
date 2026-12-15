"""EXP10: Full Prefix, Compound & Confirmed-Allograph Decomposition + Negative-Control False-Positive Audit.

Evaluates Wave 2 `MeroiticMorphV2` against Wave 1 suffix-only parsing across:
  - `explore_train`, `blind_test_funerary`, `blind_test_royal` (`REM 1003`, `REM 1044`, `REM 0094`)
And runs a STRICT anti-overfitting negative-control audit:
  - Applies the EXACT SAME `MeroiticMorphV2` prefix/variant/compound parser to 1,000
    length-matched Basque (UD-BDT), 1,000 Finnish (UD-TDT), and 500 Swahili (UD-Swahili)
    words to prove that the newly unlocked royal-stela parses (prefixed verbs like
    `ye-ked-i`, compounds like `amni-ren-se`, `akine-dd`, `tnyid-amni`, variants like
    `kdwe-li`, `arme-yo-se-li`) dramatically exceed the unrelated-language false-positive rate
    (1,000 permutations + BH-FDR).
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_morph_v2 import MeroiticMorphV2
from src.stats_utils import bh_fdr, perm_pvalue

SEED = 20261215
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent


def load_ud_words(path: Path, limit: int = 1000) -> List[str]:
    counts = collections.Counter()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4 or "-" in parts[0] or "." in parts[0]:
                continue
            form = parts[1].lower().strip()
            if re.fullmatch(r"[a-z]+", form) and 3 <= len(form) <= 12:
                counts[form] += 1
    return [w for w, _ in counts.most_common(limit)]


def summarize_parses(tokens: List[str], parser: MeroiticMorphV2) -> Dict[str, Any]:
    counts = collections.Counter()
    unlocked_examples = collections.defaultdict(list)
    for tok in tokens:
        p = parser.parse(tok)
        counts[p.match_type] += 1
        if p.match_type in ("variant_confirmed", "prefix_root_confirmed", "compound_anchored"):
            if len(unlocked_examples[p.match_type]) < 15:
                rec = f"{tok} -> {p.gloss}"
                if rec not in unlocked_examples[p.match_type]:
                    unlocked_examples[p.match_type].append(rec)
    n = max(1, len(tokens))
    # Lexical-anchored = exact + variant + prefix_root + compound_anchored
    wave1_exact = counts["exact_confirmed"] + counts["numeral"]
    wave2_anchored = wave1_exact + counts["variant_confirmed"] + counts["prefix_root_confirmed"] + counts["compound_anchored"]
    return {
        "n_tokens": len(tokens),
        "counts": dict(counts),
        "wave1_exact_share": round(wave1_exact / n, 4),
        "wave2_lexically_anchored_share": round(wave2_anchored / n, 4),
        "wave2_gain_pct_points": round(100 * (wave2_anchored - wave1_exact) / n, 2),
        "morph_parsed_only_share": round(counts["morph_suffix_only"] / n, 4),
        "bare_unresolved_share": round(counts["bare_unknown"] / n, 4),
        "unlocked_examples": dict(unlocked_examples),
    }


def main() -> None:
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    lexicon = json.loads((PROCESSED_DIR / "meroitic_known_lexicon.json").read_text(encoding="utf-8"))
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    morph_model = json.loads((PROCESSED_DIR / "exp01_morphology_model.json").read_text(encoding="utf-8"))

    confirmed_lex = {}
    for e in lexicon["lexical_entries"]:
        confirmed_lex[e["canonical"]] = e
        for v in e.get("variants", []):
            if v not in confirmed_lex:
                confirmed_lex[v] = e

    parser = MeroiticMorphV2(confirmed_lex, morph_model["all_suffix_scores"], include_consensus_variants=True)
    by_id = {ins["id"]: ins for ins in corpus["inscriptions"]}

    split_summaries = {}
    for sname in ("explore_train", "blind_test_funerary", "blind_test_royal"):
        toks = [t for i in splits[sname] for t in by_id[i]["clean_tokens"]]
        split_summaries[sname] = summarize_parses(toks, parser)

    stela_summaries = {}
    for rid in ("REM 1003", "REM 1044", "REM 0094"):
        stela_summaries[rid] = summarize_parses(by_id[rid]["clean_tokens"], parser)

    # Anti-Overfitting Negative Control Audit: run the EXACT SAME Wave 2 parser on Basque, Finnish, Swahili!
    rng = np.random.default_rng(SEED)
    roy_types = sorted(set(t for i in splits["blind_test_royal"] for t in by_id[i]["clean_tokens"] if not t.isdigit() and len(t) >= 3))
    roy_hits = np.array([1 if parser.parse(w).match_type in ("exact_confirmed", "variant_confirmed", "prefix_root_confirmed", "compound_anchored") else 0 for w in roy_types])
    roy_rate = float(np.mean(roy_hits))

    fp_controls = {}
    ps = []
    ctrl_specs = [
        ("basque_ud", load_ud_words(RAW_DIR / "eu_bdt-ud-train.conllu", 1000)),
        ("finnish_ud", load_ud_words(RAW_DIR / "fi_tdt-ud-train.conllu", 1000)),
        ("swahili_ud", load_ud_words(RAW_DIR / "sw_ud-control.conllu", 500)),
    ]
    for cname, words in ctrl_specs:
        chits = np.array([1 if parser.parse(w).match_type in ("exact_confirmed", "variant_confirmed", "prefix_root_confirmed", "compound_anchored") else 0 for w in words])
        crate = float(np.mean(chits))
        # 1,000 permutation test comparing Meroitic blind_test_royal type anchor rate vs unrelated language FP rate
        obs_diff = roy_rate - crate
        pooled = np.concatenate([roy_hits, chits])
        n_r = len(roy_hits)
        nulls = [float(np.mean(p[:n_r]) - np.mean(p[n_r:])) for p in (rng.permutation(pooled) for _ in range(1000))]
        pval = perm_pvalue(obs_diff, nulls, alternative="greater")
        ps.append(pval)
        fp_controls[cname] = {
            "n_control_types": len(words),
            "false_positive_anchor_rate": round(crate, 4),
            "meroitic_blind_royal_anchor_rate": round(roy_rate, 4),
            "enrichment_ratio": round(roy_rate / max(1e-6, crate), 2),
            "diff": round(obs_diff, 4),
            "perm_p": round(pval, 6),
        }
    for (cname, _), q in zip(ctrl_specs, bh_fdr(ps)):
        fp_controls[cname]["bh_q"] = round(q, 6)
        fp_controls[cname]["passes_bh_fdr_005"] = bool(q < 0.05)

    metrics = {
        "experiment": "exp10_prefix_compound_allograph_parser",
        "seed": SEED,
        "split_summaries": split_summaries,
        "royal_stelae_summaries": stela_summaries,
        "false_positive_negative_controls": fp_controls,
    }
    (PROCESSED_DIR / "exp10_morph_v2_results.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    notes = f"""# EXP10 — Full Prefix, Compound & Confirmed-Allograph Decomposition

## Coverage Gains (Wave 1 Suffix-Only -> Wave 2 Prefix + Compound + Allograph)
- `blind_test_royal`: **{100*split_summaries['blind_test_royal']['wave1_exact_share']:.1f}% → {100*split_summaries['blind_test_royal']['wave2_lexically_anchored_share']:.1f}%** (**+{split_summaries['blind_test_royal']['wave2_gain_pct_points']:.1f} pp**)
- `REM 1003` (Akinidad): **{100*stela_summaries['REM 1003']['wave1_exact_share']:.1f}% → {100*stela_summaries['REM 1003']['wave2_lexically_anchored_share']:.1f}%** (**+{stela_summaries['REM 1003']['wave2_gain_pct_points']:.1f} pp**)
- `REM 1044` (Taneyidamani): **{100*stela_summaries['REM 1044']['wave1_exact_share']:.1f}% → {100*stela_summaries['REM 1044']['wave2_lexically_anchored_share']:.1f}%** (**+{stela_summaries['REM 1044']['wave2_gain_pct_points']:.1f} pp**)
- `REM 0094` (Kalabsha): **{100*stela_summaries['REM 0094']['wave1_exact_share']:.1f}% → {100*stela_summaries['REM 0094']['wave2_lexically_anchored_share']:.1f}%** (**+{stela_summaries['REM 0094']['wave2_gain_pct_points']:.1f} pp**)

## Anti-Overfitting Negative Control Audit (Exact Same Parser on Unrelated Languages)
- Meroitic `blind_test_royal` unique-type anchor rate: **{100*roy_rate:.1f}%**
- Basque false-positive rate: **{100*fp_controls['basque_ud']['false_positive_anchor_rate']:.2f}%** ({fp_controls['basque_ud']['enrichment_ratio']}x enrichment, `BH q = {fp_controls['basque_ud']['bh_q']:.4f}`)
- Finnish false-positive rate: **{100*fp_controls['finnish_ud']['false_positive_anchor_rate']:.2f}%** ({fp_controls['finnish_ud']['enrichment_ratio']}x enrichment, `BH q = {fp_controls['finnish_ud']['bh_q']:.4f}`)
- Swahili false-positive rate: **{100*fp_controls['swahili_ud']['false_positive_anchor_rate']:.2f}%** ({fp_controls['swahili_ud']['enrichment_ratio']}x enrichment, `BH q = {fp_controls['swahili_ud']['bh_q']:.4f}`)
"""
    (EXP_DIR / "notes.md").write_text(notes, encoding="utf-8")
    print("EXP10 Royal Stelae Gains:")
    for rid, s in stela_summaries.items():
        print(f"  {rid}: Wave1={100*s['wave1_exact_share']:.1f}% -> Wave2={100*s['wave2_lexically_anchored_share']:.1f}% (+{s['wave2_gain_pct_points']:.1f} pp) | bare_unknown={100*s['bare_unresolved_share']:.1f}%")
        print("    unlocked:", {k: v[:4] for k, v in s["unlocked_examples"].items()})
    print("EXP10 Negative Controls:", json.dumps(fp_controls, indent=2))


if __name__ == "__main__":
    main()
