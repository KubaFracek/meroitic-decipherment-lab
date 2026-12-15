"""EXP14: Upgraded Interlinear Reader v2 Benchmark & Extended 100-Token Royal Stelae Editions.

Compares Wave 1 vs Wave 2 (`strict_blind`) coverage across all frozen splits and writes
extended 100-token interlinear editions for `REM 1003` (Akinidad), `REM 1044` (Taneyidamani),
and `REM 0094` (Kalabsha) into `experiments/exp14_reader_v2_and_royal_editions/readable_editions_v2/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_reader import MeroiticInterlinearReader

PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent
EDITIONS_V2_DIR = EXP_DIR / "readable_editions_v2"


def main() -> None:
    EDITIONS_V2_DIR.mkdir(parents=True, exist_ok=True)
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    by_id = {ins["id"]: ins for ins in corpus["inscriptions"]}

    reader_v2_blind = MeroiticInterlinearReader(strict_blind=True, use_v2_morph=True)
    reader_v2_std = MeroiticInterlinearReader(strict_blind=False, use_v2_morph=True)

    # Split-wide comparison in strict_blind
    split_v2: Dict[str, Any] = {}
    for sname in ("explore_train", "blind_test_funerary", "blind_test_royal"):
        toks = [t for i in splits[sname] for t in by_id[i]["tokens"]]
        agg = reader_v2_blind.analyze_tokens(toks, max_tokens=None)
        split_v2[sname] = {
            "n_non_lacuna_tokens": agg["n_non_lacuna_tokens"],
            "tier_fractions_non_lacuna": agg["tier_fractions_non_lacuna"],
            "tier_counts": agg["tier_counts"],
        }

    # Extended 100-token readable editions for the 3 long royal stelae
    royal_v2: Dict[str, Any] = {}
    for rid, title in [
        ("REM 1003", "REM 1003 — Great Stela of Amanirenas & Akinidad (Hamadab, v2 opening 100 tokens)"),
        ("REM 1044", "REM 1044 — Great Stela of King Taneyidamani (Gebel Barkal, v2 opening 100 tokens)"),
        ("REM 0094", "REM 0094 — Kalabsha Inscription of King Kharamadoye (Talmis, v2 opening 100 tokens)"),
    ]:
        ins = by_id[rid]
        full_b = reader_v2_blind.analyze_tokens(ins["tokens"], max_tokens=None)
        ex_std = reader_v2_std.analyze_tokens(ins["tokens"], max_tokens=100)
        md = reader_v2_std.format_markdown(
            title,
            ex_std,
            {"Site": ins["site_group"], "Full Clean Tokens": ins["n_clean_tokens"], "Lacuna Barriers (`□`)": ins["n_lacuna_barriers"]},
        )
        slug = rid.lower().replace(" ", "_")
        (EDITIONS_V2_DIR / f"{slug}_v2_100tok.md").write_text(md, encoding="utf-8")
        royal_v2[rid] = {
            "n_non_lacuna_tokens": full_b["n_non_lacuna_tokens"],
            "strict_blind_tier_fractions": full_b["tier_fractions_non_lacuna"],
            "parsed_or_confirmed_share": round(
                full_b["tier_fractions_non_lacuna"]["Tier A"] + full_b["tier_fractions_non_lacuna"]["Tier C"], 4
            ),
        }

    metrics = {
        "experiment": "exp14_reader_v2_and_royal_editions",
        "split_wide_strict_blind_v2": split_v2,
        "royal_stelae_strict_blind_v2": royal_v2,
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "notes.md").write_text(
        "# EXP14 — Interlinear Reader v2 & Extended Royal Editions\n\n"
        f"- `blind_test_funerary` (`strict_blind` v2): Tier A = **{100*split_v2['blind_test_funerary']['tier_fractions_non_lacuna']['Tier A']:.1f}%**, Tier C = **{100*split_v2['blind_test_funerary']['tier_fractions_non_lacuna']['Tier C']:.1f}%**\n"
        f"- `blind_test_royal` (`strict_blind` v2): Tier A = **{100*split_v2['blind_test_royal']['tier_fractions_non_lacuna']['Tier A']:.1f}%**, Tier C = **{100*split_v2['blind_test_royal']['tier_fractions_non_lacuna']['Tier C']:.1f}%**\n"
        f"- `REM 1003` (`strict_blind` v2): Tier A = **{100*royal_v2['REM 1003']['strict_blind_tier_fractions']['Tier A']:.1f}%**, Tier A+C = **{100*royal_v2['REM 1003']['parsed_or_confirmed_share']:.1f}%**\n"
        f"- `REM 1044` (`strict_blind` v2): Tier A = **{100*royal_v2['REM 1044']['strict_blind_tier_fractions']['Tier A']:.1f}%**, Tier A+C = **{100*royal_v2['REM 1044']['parsed_or_confirmed_share']:.1f}%**\n"
        f"- `REM 0094` (`strict_blind` v2): Tier A = **{100*royal_v2['REM 0094']['strict_blind_tier_fractions']['Tier A']:.1f}%**, Tier A+C = **{100*royal_v2['REM 0094']['parsed_or_confirmed_share']:.1f}%**\n",
        encoding="utf-8",
    )
    print("EXP14 Split v2:", json.dumps(split_v2, indent=2))
    print("EXP14 Royal v2:", json.dumps(royal_v2, indent=2))


if __name__ == "__main__":
    main()
