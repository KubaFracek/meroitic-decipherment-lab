"""EXP31: Reader v5 (`ps-` Verbal Prefix + WSD + Napatan Zone Tagging) & Complete SOV
Interlinear Editions of ALL 490 words of `REM 1003` (FHN) and ALL 234 words of `REM 0094` (Kalabsha).

Runs strictly in `strict_blind=True` mode (Tier B = 0%, zero hallucinated translations),
measures end-to-end Tier A / Tier C / Tier D coverage across `blind_test_funerary` and the
complete royal stelae (`REM 1003`, `REM 0094`, `REM 1044`), and emits complete, untruncated
Markdown editions with Unicode Cursive (`U+109A0–U+109B7`), transliteration, morphology,
SOV clauses, and `EXP28` Napatan thematic zone headers.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_reader import MeroiticInterlinearReader
from src.meroitic_script import LACUNA_BARRIER

PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent
EDITIONS_DIR = EXP_DIR / "readable_editions_v5"


def summarize_reader_result(res: Dict[str, Any]) -> Dict[str, Any]:
    non_gap = [t for t in res["tokens"] if t["token_canonical"] != LACUNA_BARRIER]
    n = len(non_gap) or 1
    ta = sum(1 for t in non_gap if t["tier"] == "Tier A")
    tb = sum(1 for t in non_gap if t["tier"] == "Tier B")
    tc = sum(1 for t in non_gap if t["tier"] == "Tier C")
    td = sum(1 for t in non_gap if t["tier"] == "Tier D")
    n_ps = sum(1 for t in non_gap if t["match_type"] == "ps_verbal_prefix_parsed")
    n_wsd = sum(1 for t in non_gap if t["match_type"] == "contextual_wsd")
    n_ono = sum(1 for t in non_gap if t["match_type"] == "syntactic_onomastic_slot")

    # Per-block (8 equal blocks) Tier A & Tier A+C breakdown for Plate 6
    bsz = max(1, len(non_gap) // 8)
    blocks = []
    for b in range(8):
        sub = non_gap[b * bsz : (len(non_gap) if b == 7 else (b + 1) * bsz)]
        nb = len(sub) or 1
        blocks.append({
            "block": b,
            "n_tokens": len(sub),
            "tier_a_pct": round(100.0 * sum(1 for t in sub if t["tier"] == "Tier A") / nb, 2),
            "tier_ac_pct": round(100.0 * sum(1 for t in sub if t["tier"] in ("Tier A", "Tier C")) / nb, 2),
        })

    return {
        "n_non_lacuna_tokens": len(non_gap),
        "n_clauses": len(res.get("sov_clauses", [])),
        "tier_a_count": ta,
        "tier_b_count": tb,
        "tier_c_count": tc,
        "tier_d_count": td,
        "tier_a_pct": round(100.0 * ta / n, 2),
        "tier_ac_pct": round(100.0 * (ta + tc) / n, 2),
        "ps_verbal_prefix_parsed": n_ps,
        "contextual_wsd_tokens": n_wsd,
        "syntactic_onomastic_tokens": n_ono,
        "per_block_resolution": blocks,
    }


def main() -> None:
    EDITIONS_DIR.mkdir(parents=True, exist_ok=True)
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    mw = json.loads((PROCESSED_DIR / "exp17_multi_witness_royal.json").read_text(encoding="utf-8"))
    by_id = {x["id"]: x for x in corpus["inscriptions"]}

    reader = MeroiticInterlinearReader(strict_blind=True, use_v2_morph=True, use_v3_lexicon=True)

    # 1. Blind funerary holdout (67 unseen epitaphs)
    fun_tokens: List[str] = []
    for rid in splits["blind_test_funerary"]:
        if rid in by_id:
            fun_tokens.extend(by_id[rid]["tokens"])
            fun_tokens.append(LACUNA_BARRIER)
    fun_res = reader.analyze_tokens(fun_tokens, max_tokens=None, include_clauses=False)
    fun_sum = summarize_reader_result(fun_res)

    # 2. COMPLETE REM 1003 (FHN, ALL 490 clean tokens) with EXP28 Napatan zones
    rem1003_toks = mw["REM 1003"]["tokens"]
    rem1003_res = reader.analyze_tokens(rem1003_toks, max_tokens=None, include_clauses=True, rem_id_for_zones="REM 1003")
    rem1003_sum = summarize_reader_result(rem1003_res)
    md_1003 = reader.format_markdown(
        "REM 1003 — Complete Hamadab Stela of Queen Amanirenas & Prince Akinidad (FHN Full 490w Witness, Reader v5)",
        rem1003_res,
        metadata={"Site": "Hamadab / Meroe", "Witness": "FHN II #165 (Complete 490 clean tokens)", "Mode": "strict_blind (Tier B = 0)"},
    )
    (EDITIONS_DIR / "rem_1003_complete_490w_v5.md").write_text(md_1003, encoding="utf-8")

    # 3. COMPLETE REM 0094 (Kalabsha FHN, ALL 234 clean tokens) with EXP28 Napatan zones
    rem0094_toks = mw["REM 0094"]["tokens"]
    rem0094_res = reader.analyze_tokens(rem0094_toks, max_tokens=None, include_clauses=True, rem_id_for_zones="REM 0094")
    rem0094_sum = summarize_reader_result(rem0094_res)
    md_0094 = reader.format_markdown(
        "REM 0094 — Complete Kalabsha Inscription of King Kharamadoye (FHN Full 234w Witness, Reader v5)",
        rem0094_res,
        metadata={"Site": "Kalabsha (Talmis)", "Witness": "FHN III #300 (Complete 234 clean tokens)", "Mode": "strict_blind (Tier B = 0)"},
    )
    (EDITIONS_DIR / "rem_0094_complete_234w_v5.md").write_text(md_0094, encoding="utf-8")

    # 4. COMPLETE REM 1044 metrics + 150-word opening edition with EXP28 Napatan zones
    rem1044_toks = by_id["REM 1044"]["tokens"]
    rem1044_full_res = reader.analyze_tokens(rem1044_toks, max_tokens=None, include_clauses=True, rem_id_for_zones="REM 1044")
    rem1044_sum = summarize_reader_result(rem1044_full_res)
    rem1044_150_res = reader.analyze_tokens(rem1044_toks, max_tokens=150, include_clauses=True, rem_id_for_zones="REM 1044")
    md_1044 = reader.format_markdown(
        "REM 1044 — Great Stela of King Taneyidamani (Opening 150 Tokens, Reader v5)",
        rem1044_150_res,
        metadata={"Site": "Gebel Barkal", "Witness": "FHN I #152 (150/722 tokens shown)", "Mode": "strict_blind (Tier B = 0)"},
    )
    (EDITIONS_DIR / "rem_1044_opening_150w_v5.md").write_text(md_1044, encoding="utf-8")

    # Collect sample `ps-` verbal prefix tokens parsed across the corpus for verification
    ps_samples = [
        {"token": t["token_canonical"], "morph": f"{'-'.join(t['prefixes'])}-{t['stem']}" + (f"-{'-'.join(t['suffixes'])}" if t["suffixes"] else ""), "gloss": t["gloss"]}
        for res in (fun_res, rem1003_res, rem0094_res, rem1044_full_res)
        for t in res["tokens"]
        if t["match_type"] == "ps_verbal_prefix_parsed"
    ]

    metrics = {
        "experiment": "exp31_reader_v5_and_complete_rem1003_edition",
        "reader_version": "v5_ps_napatan",
        "strict_blind": True,
        "benchmarks": {
            "blind_test_funerary": fun_sum,
            "rem_1003_fhn_complete": rem1003_sum,
            "rem_0094_fhn_complete": rem0094_sum,
            "rem_1044_complete": rem1044_sum,
        },
        "ps_verbal_prefix_tokens_parsed_total": len(ps_samples),
        "ps_verbal_prefix_samples": ps_samples[:20],
        "editions_generated": [
            "readable_editions_v5/rem_1003_complete_490w_v5.md",
            "readable_editions_v5/rem_0094_complete_234w_v5.md",
            "readable_editions_v5/rem_1044_opening_150w_v5.md",
        ],
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# EXP31 — Reader v5 (`ps-` Verbal Prefix + WSD + Napatan Zones) & Complete Royal Editions",
        "",
        "| Benchmark (`strict_blind`, `Tier B = 0`) | Clean Tokens | SOV Clauses | Tier A (%) | Tier A+C (%) | `ps-` Parsed | WSD | Onomastic |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in metrics["benchmarks"].items():
        lines.append(
            f"| `{name}` | {s['n_non_lacuna_tokens']} | {s['n_clauses']} | **{s['tier_a_pct']:.2f}%** | **{s['tier_ac_pct']:.2f}%** | {s['ps_verbal_prefix_parsed']} | {s['contextual_wsd_tokens']} | {s['syntactic_onomastic_tokens']} |"
        )
    lines += [
        "",
        "## Complete Interlinear Editions Generated",
        "- `readable_editions_v5/rem_1003_complete_490w_v5.md` (**ALL 490 clean words** of the Akinidad Stela, 100% untruncated)",
        "- `readable_editions_v5/rem_0094_complete_234w_v5.md` (**ALL 234 clean words** of the Kalabsha Inscription, 100% untruncated)",
        "- `readable_editions_v5/rem_1044_opening_150w_v5.md` (Opening 150 tokens of Taneyidamani)",
    ]
    (EXP_DIR / "notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("EXP31 Reader v5 (strict_blind, Tier B = 0) Benchmarks:")
    for name, s in metrics["benchmarks"].items():
        print(f"  {name:24s}: tokens={s['n_non_lacuna_tokens']:4d} clauses={s['n_clauses']:3d} TierA={s['tier_a_pct']:5.2f}% TierA+C={s['tier_ac_pct']:5.2f}% ps={s['ps_verbal_prefix_parsed']} wsd={s['contextual_wsd_tokens']}")


if __name__ == "__main__":
    main()
