"""EXP20: Reader v3 + Full-Sentence SOV Translator Benchmark across Wave 1 -> Wave 2 -> Wave 3.

Evaluates `MeroiticInterlinearReader` v3 (`strict_blind` and `standard` modes) across:
  - All 3 frozen splits (`explore_train`, `blind_test_funerary`, `blind_test_royal`)
  - All 3 major royal stelae (`REM 1003` Griffith 340w & FHN 490w, `REM 1044` 722w, `REM 0094` 226w)
  - Unseen blind funerary epitaphs (`Sh. 19` Shablul, Faras funerary stelae)
Writes full clause-by-clause SOV translated editions to
`experiments/exp20_reader_v3_and_sov_translator/readable_editions_v3/`.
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
EDITIONS_V3_DIR = EXP_DIR / "readable_editions_v3"


def main() -> None:
    EDITIONS_V3_DIR.mkdir(parents=True, exist_ok=True)
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    mw = json.loads((PROCESSED_DIR / "exp17_multi_witness_royal.json").read_text(encoding="utf-8"))
    by_id = {ins["id"]: ins for ins in corpus["inscriptions"]}

    reader_blind = MeroiticInterlinearReader(strict_blind=True, use_v3_lexicon=True)
    reader_std = MeroiticInterlinearReader(strict_blind=False, use_v3_lexicon=True)

    # Split-wide strict_blind vs standard coverage
    split_bench: Dict[str, Any] = {}
    for sname in ("explore_train", "blind_test_funerary", "blind_test_royal"):
        # Analyze per inscription so syntactic onomastic frames never cross inscription boundaries!
        agg_b = {"Tier A": 0, "Tier B": 0, "Tier C": 0, "Tier D": 0, "non_lacuna": 0, "clauses": 0}
        agg_s = {"Tier A": 0, "Tier B": 0, "Tier C": 0, "Tier D": 0, "non_lacuna": 0}
        for i in splits[sname]:
            ins = by_id[i]
            rb = reader_blind.analyze_tokens(ins["tokens"], include_clauses=True)
            rs = reader_std.analyze_tokens(ins["tokens"], include_clauses=False)
            agg_b["non_lacuna"] += rb["n_non_lacuna_tokens"]
            agg_b["clauses"] += len(rb["sov_clauses"])
            agg_s["non_lacuna"] += rs["n_non_lacuna_tokens"]
            for t in rb["tokens"]:
                if t["token_canonical"] != "□":
                    agg_b[t["tier"]] += 1
            for t in rs["tokens"]:
                if t["token_canonical"] != "□":
                    agg_s[t["tier"]] += 1
        nb = max(1, agg_b["non_lacuna"])
        ns = max(1, agg_s["non_lacuna"])
        split_bench[sname] = {
            "n_non_lacuna_tokens": agg_b["non_lacuna"],
            "n_sov_clauses": agg_b["clauses"],
            "strict_blind_fractions": {k: round(agg_b[k] / nb, 4) for k in ("Tier A", "Tier B", "Tier C", "Tier D")},
            "standard_fractions": {k: round(agg_s[k] / ns, 4) for k in ("Tier A", "Tier B", "Tier C", "Tier D")},
            "strict_blind_A_plus_C": round((agg_b["Tier A"] + agg_b["Tier C"]) / nb, 4),
            "standard_A_plus_B": round((agg_s["Tier A"] + agg_s["Tier B"]) / ns, 4),
        }

    # Royal Stelae + Unseen Funerary Benchmark Editions with full SOV translation
    targets = [
        ("Sh. 19", by_id["Sh. 19"]["tokens"], "Unseen Funerary Epitaph Sh. 19 (Shablul, blind_test_funerary — SOV Translation)", 50),
        ("REM 1003", by_id["REM 1003"]["tokens"], "REM 1003 (Griffith 1917, Hamadab, blind_test_royal — Opening 80 Tokens + SOV)", 80),
        ("REM 1003_FHN", mw["REM 1003"]["tokens"], "REM 1003 (Full FHN Witness, 490w, Hamadab — Opening 80 Tokens + SOV)", 80),
        ("REM 1044", by_id["REM 1044"]["tokens"], "REM 1044 (Taneyidamani, Gebel Barkal, blind_test_royal — Opening 80 Tokens + SOV)", 80),
        ("REM 0094", by_id["REM 0094"]["tokens"], "REM 0094 (Kharamadoye, Kalabsha, blind_test_royal — Opening 80 Tokens + SOV)", 80),
    ]

    monument_bench: Dict[str, Any] = {}
    for key, toks, title, max_tok in targets:
        full_b = reader_blind.analyze_tokens(toks, include_clauses=True)
        full_s = reader_std.analyze_tokens(toks, include_clauses=False)
        ex_s = reader_std.analyze_tokens(toks, max_tokens=max_tok, include_clauses=True)
        md = reader_std.format_markdown(title, ex_s, {"Monument": key, "Full Clean Tokens": full_b["n_non_lacuna_tokens"], "SOV Clauses": len(full_b["sov_clauses"])})
        slug = key.lower().replace(" ", "_").replace(".", "")
        (EDITIONS_V3_DIR / f"{slug}_v3_sov.md").write_text(md, encoding="utf-8")
        monument_bench[key] = {
            "n_non_lacuna_tokens": full_b["n_non_lacuna_tokens"],
            "n_sov_clauses": len(full_b["sov_clauses"]),
            "strict_blind_fractions": full_b["tier_fractions_non_lacuna"],
            "standard_fractions": full_s["tier_fractions_non_lacuna"],
            "strict_blind_A_plus_C": round(full_b["tier_fractions_non_lacuna"]["Tier A"] + full_b["tier_fractions_non_lacuna"]["Tier C"], 4),
            "standard_A_plus_B": round(full_s["tier_fractions_non_lacuna"]["Tier A"] + full_s["tier_fractions_non_lacuna"]["Tier B"], 4),
        }

    metrics = {
        "experiment": "exp20_reader_v3_and_sov_translator",
        "split_benchmarks_v3": split_bench,
        "monument_benchmarks_v3": monument_bench,
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "notes.md").write_text(
        "# EXP20 — Reader v3 & Full-Sentence SOV Clause Translator\n\n"
        f"- `blind_test_funerary` (`strict_blind` v3): Tier A = **{100*split_bench['blind_test_funerary']['strict_blind_fractions']['Tier A']:.1f}%** (Tier A+C = **{100*split_bench['blind_test_funerary']['strict_blind_A_plus_C']:.1f}%**; standard A+B = **{100*split_bench['blind_test_funerary']['standard_A_plus_B']:.1f}%**)\n"
        f"- `blind_test_royal` (`strict_blind` v3): Tier A = **{100*split_bench['blind_test_royal']['strict_blind_fractions']['Tier A']:.1f}%** (Tier A+C = **{100*split_bench['blind_test_royal']['strict_blind_A_plus_C']:.1f}%**; standard A+B = **{100*split_bench['blind_test_royal']['standard_A_plus_B']:.1f}%**)\n"
        f"- `REM 1003` (Griffith): strict_blind Tier A = **{100*monument_bench['REM 1003']['strict_blind_fractions']['Tier A']:.1f}%** (A+C = **{100*monument_bench['REM 1003']['strict_blind_A_plus_C']:.1f}%**)\n"
        f"- `REM 1003_FHN` (490w full witness): strict_blind Tier A = **{100*monument_bench['REM 1003_FHN']['strict_blind_fractions']['Tier A']:.1f}%** (A+C = **{100*monument_bench['REM 1003_FHN']['strict_blind_A_plus_C']:.1f}%**)\n"
        f"- `REM 1044` (722w): strict_blind Tier A = **{100*monument_bench['REM 1044']['strict_blind_fractions']['Tier A']:.1f}%** (A+C = **{100*monument_bench['REM 1044']['strict_blind_A_plus_C']:.1f}%**)\n"
        f"- `REM 0094` (226w): strict_blind Tier A = **{100*monument_bench['REM 0094']['strict_blind_fractions']['Tier A']:.1f}%** (A+C = **{100*monument_bench['REM 0094']['strict_blind_A_plus_C']:.1f}%**)\n",
        encoding="utf-8",
    )
    print("EXP20 Splits v3:", json.dumps(split_bench, indent=2))
    print("EXP20 Monuments v3:", json.dumps(monument_bench, indent=2))


if __name__ == "__main__":
    main()
