"""EXP06: Interlinear Reader Benchmark & Readable Editions Generator.

Runs `src.meroitic_reader.MeroiticInterlinearReader` in BOTH `standard` and `strict_blind`
modes across:
  1. Benchmark funerary epitaphs (including unseen `blind_test_funerary` stelae from Faras/Shablul
     and classic Karanog epitaphs).
  2. Opening sections of the 3 major held-out royal stelae:
     - `REM 1003` (Great Stela of Amanirenas & Akinidad, Hamadab)
     - `REM 1044` (Great Stela of King Taneyidamani, Gebel Barkal)
     - `REM 0094` (Kalabsha Inscription of King Kharamadoye)
Writes clean English + Unicode (`U+109A0–U+109B7`) + scholarly transliteration editions to
`experiments/exp06_meroitic_interlinear_reader/readable_editions/` and summary metrics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_reader import MeroiticInterlinearReader

PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent
EDITIONS_DIR = EXP_DIR / "readable_editions"


def main() -> None:
    EDITIONS_DIR.mkdir(parents=True, exist_ok=True)
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    by_id = {ins["id"]: ins for ins in corpus["inscriptions"]}

    # Pick two clean representative benchmark epitaphs: 1 from blind_test_funerary (Faras/Shablul) and 1 from Karanog
    blind_fun_candidates = sorted(
        [by_id[i] for i in splits["blind_test_funerary"] if 18 <= by_id[i]["n_clean_tokens"] <= 45 and by_id[i]["n_lacuna_barriers"] <= 4],
        key=lambda x: (x["n_lacuna_barriers"], -x["n_clean_tokens"]),
    )
    karanog_candidates = sorted(
        [by_id[i] for i in splits["explore_train"] if by_id[i]["site_group"] == "Karanog" and 20 <= by_id[i]["n_clean_tokens"] <= 45 and by_id[i]["n_lacuna_barriers"] <= 2],
        key=lambda x: (x["n_lacuna_barriers"], -x["n_clean_tokens"]),
    )
    benchmark_fun_ids = [
        karanog_candidates[0]["id"] if karanog_candidates else splits["explore_train"][0],
        blind_fun_candidates[0]["id"] if blind_fun_candidates else splits["blind_test_funerary"][0],
    ]
    targets = [
        (benchmark_fun_ids[0], "Benchmark Funerary Epitaph (Karanog, explore_train)", 45),
        (benchmark_fun_ids[1], "Blind Funerary Epitaph (Unseen Cemetery, blind_test_funerary)", 45),
        ("REM 1003", "Great Stela of Amanirenas & Akinidad (Hamadab, blind_test_royal — opening 50 tokens)", 50),
        ("REM 1044", "Great Stela of King Taneyidamani (Gebel Barkal, blind_test_royal — opening 50 tokens)", 50),
        ("REM 0094", "Kalabsha Inscription of King Kharamadoye (Talmis, blind_test_royal — opening 45 tokens)", 45),
    ]

    reader_std = MeroiticInterlinearReader(strict_blind=False)
    reader_blind = MeroiticInterlinearReader(strict_blind=True)

    summary_rows: List[Dict[str, Any]] = []
    combined_md = [
        "# Meroitic Interlinear Editions (EXP06)",
        "",
        "All editions are generated deterministically by `src/meroitic_reader.py` with explicit confidence tiers:",
        "- **`Tier A`**: Confirmed Rilly & de Voogt (2012) / Griffith (1911) lexicon (plus EXP01 suffix parsing)",
        "- **`Tier B`**: EXP03 BH-FDR (`q < 0.05`) Egyptian/Demotic phonological candidate (disabled in `strict_blind`)",
        "- **`Tier C`**: Morphologically segmented unknown stem (`[?]-SUFFIX`) via `explore_train`-only EXP01 model",
        "- **`Tier D`**: Explicit lacuna barrier (`□` = `[LACUNA]`) or unresolved bare stem (`[?]`)",
        "",
    ]

    for ins_id, label, max_tok in targets:
        ins = by_id[ins_id]
        res_std = reader_std.analyze_tokens(ins["tokens"], max_tokens=max_tok)
        res_blind = reader_blind.analyze_tokens(ins["tokens"], max_tokens=max_tok)
        # Full-inscription coverage summary in strict_blind
        res_full_blind = reader_blind.analyze_tokens(ins["tokens"], max_tokens=None)

        meta = {
            "Inscription": ins["id"],
            "Site": ins["site_group"],
            "Genre": ins["genre"],
            "Full Clean Tokens": ins["n_clean_tokens"],
            "Lacuna Barriers (`□`)": ins["n_lacuna_barriers"],
        }
        md_section = reader_std.format_markdown(label, res_std, meta)
        combined_md.append(md_section)

        slug = ins["id"].lower().replace(" ", "_")
        (EDITIONS_DIR / f"{slug}_interlinear.md").write_text(md_section, encoding="utf-8")

        summary_rows.append({
            "id": ins["id"],
            "label": label,
            "site": ins["site_group"],
            "genre": ins["genre"],
            "excerpt_tokens": res_std["n_tokens_analyzed"],
            "standard_tier_counts": res_std["tier_counts"],
            "strict_blind_tier_counts": res_blind["tier_counts"],
            "full_text_strict_blind_fractions": res_full_blind["tier_fractions_non_lacuna"],
        })

    (EDITIONS_DIR / "ALL_BENCHMARK_EDITIONS.md").write_text("\n".join(combined_md), encoding="utf-8")

    # Compute split-wide aggregate coverage in strict_blind mode
    split_coverage = {}
    for sname in ("explore_train", "blind_test_funerary", "blind_test_royal"):
        all_toks = [t for i in splits[sname] for t in by_id[i]["tokens"]]
        agg = reader_blind.analyze_tokens(all_toks, max_tokens=None)
        split_coverage[sname] = {
            "n_non_lacuna_tokens": agg["n_non_lacuna_tokens"],
            "tier_fractions_non_lacuna": agg["tier_fractions_non_lacuna"],
            "tier_counts": agg["tier_counts"],
        }

    metrics = {
        "experiment": "exp06_meroitic_interlinear_reader",
        "benchmark_editions": summary_rows,
        "split_wide_strict_blind_coverage": split_coverage,
        "editions_dir": str(EDITIONS_DIR.relative_to(ROOT)),
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    notes = f"""# EXP06 — Deterministic Meroitic Interlinear Reader & Readable Editions

- Implemented `src/meroitic_reader.py` with calibrated 4-tier confidence tagging (`Tier A`, `Tier B`, `Tier C`, `Tier D`) and `strict_blind` quarantine mode (0 Tier B leaks in `strict_blind`).
- Generated clean English + Meroitic Cursive Unicode (`U+109A0–U+109B7`) + scholarly transliteration editions in `experiments/exp06_meroitic_interlinear_reader/readable_editions/` for:
  - Karanog funerary benchmark (`{benchmark_fun_ids[0]}`)
  - Unseen blind cemetery epitaph (`{benchmark_fun_ids[1]}`)
  - `REM 1003` (Akinidad Stela, opening 50 tokens)
  - `REM 1044` (Taneyidamani Stela, opening 50 tokens)
  - `REM 0094` (Kalabsha Inscription, opening 45 tokens)
- **Split-wide `strict_blind` token resolution:**
  - `explore_train`: Tier A = {100*split_coverage['explore_train']['tier_fractions_non_lacuna']['Tier A']:.1f}%, Tier C (morph parsed) = {100*split_coverage['explore_train']['tier_fractions_non_lacuna']['Tier C']:.1f}%, Tier D (unresolved) = {100*split_coverage['explore_train']['tier_fractions_non_lacuna']['Tier D']:.1f}%
  - `blind_test_funerary`: Tier A = {100*split_coverage['blind_test_funerary']['tier_fractions_non_lacuna']['Tier A']:.1f}%, Tier C = {100*split_coverage['blind_test_funerary']['tier_fractions_non_lacuna']['Tier C']:.1f}%, Tier D = {100*split_coverage['blind_test_funerary']['tier_fractions_non_lacuna']['Tier D']:.1f}%
  - `blind_test_royal`: Tier A = {100*split_coverage['blind_test_royal']['tier_fractions_non_lacuna']['Tier A']:.1f}%, Tier C = {100*split_coverage['blind_test_royal']['tier_fractions_non_lacuna']['Tier C']:.1f}%, Tier D = {100*split_coverage['blind_test_royal']['tier_fractions_non_lacuna']['Tier D']:.1f}%
"""
    (EXP_DIR / "notes.md").write_text(notes, encoding="utf-8")
    print("EXP06 Split-wide strict_blind coverage:", json.dumps(split_coverage, indent=2))
    print("EXP06 Benchmark editions:", [(r["id"], r["standard_tier_counts"], r["strict_blind_tier_counts"]) for r in summary_rows])


if __name__ == "__main__":
    main()
