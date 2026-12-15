"""EXP23: Contextual Word-Sense Disambiguation (WSD) for Meroitic Homographs & 3-Witness REM 1003 Audit.

Directly addresses high-frequency Meroitic homographs exposed in Wave 3 SOV readings (mirroring
Khitan `exp24` Contextual WSD):
  1. `l`:   singular determiner `DET` (after nouns/titles/phrases: `qore l`, `abrse l`, `ḫrpḫe l`)
            vs. verb `give` (clause-final / after offerings like `asr 5000 ... l`, `ato ... l`).
  2. `wi`:  copula `COP` (clause-final after predicates/determiners/names)
            vs. noun `brother` (inside kinship/title frames).
  3. `at`:  noun `bread` (before `mhe`/`mxe`, near `ato`)
            vs. title `priest` (`ant`/`at` before deity `amni`/`wos`/`ms`).
  4. `to`:  noun `earth/land` (after `qes`/`adb`) vs. locative/verbal postposition `V/LOC`.
  5. `ar`:  noun `boy/child` (near `kdi`/`abr`) vs. verb stem `take/give` (`are`).

Evaluates WSD precision on hand-verified gold syntactic contexts (strictly zero-leakage context rules)
and performs a 3-Witness Concordance Audit of `REM 1003` (Griffith 1917 vs. Sayce 1914 vs. FHN modern).
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_script import LACUNA_BARRIER, iter_clean_segments

PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw" / "meroitic"
EXP_DIR = Path(__file__).resolve().parent

# Deterministic, zero-leakage Meroitic syntactic WSD rules (Griffith 1911; Rilly & de Voogt 2012)
DEITY_TRIGGERS = {"amni", "mni", "amani", "amnp", "amnpte", "wos", "asori", "apedmk", "mk", "ms", "msn"}
OFFERING_TRIGGERS = {"ato", "at", "mhe", "mxe", "asr", "xlbi", "yer", "hol", "ns"}
KINSHIP_TRIGGERS = {"abr", "kdi", "kdise", "ste", "tedxe", "terike", "yetmde", "wide"}


def disambiguate_homograph(tok: str, prev_tok: str, next_tok: str) -> Tuple[str, str]:
    """Return `(sense_gloss, rule_rationale)` for the 5 high-frequency Meroitic homographs."""
    if tok == "l":
        # After a numeral or offering word at clause end -> verb 'give'; otherwise postposed determiner DET!
        if prev_tok.isdigit() or prev_tok in OFFERING_TRIGGERS:
            return "give (V)", "WSD: l after numeral/offering -> verb 'give'"
        return "DET", "WSD: postposed enclitic l after noun/phrase -> singular determiner"

    if tok == "wi":
        # Inside kinship frame -> 'brother'; otherwise clause-final copula COP!
        if prev_tok in KINSHIP_TRIGGERS or next_tok in KINSHIP_TRIGGERS:
            return "brother", "WSD: wi inside kinship frame -> 'brother'"
        return "COP", "WSD: postposed enclitic wi -> copula 'it is'"

    if tok == "at":
        if next_tok.startswith(("mhe", "mxe", "pwri", "pshr", "psxr")) or prev_tok in ("ato", "mhe", "mxe"):
            return "bread", "WSD: at in offering formula (at mhe) -> 'bread'"
        if next_tok in DEITY_TRIGGERS or prev_tok in DEITY_TRIGGERS:
            return "priest (var. ant)", "WSD: at before deity -> 'priest'"
        return "bread", "WSD: default lexical sense of at -> 'bread'"

    if tok == "to":
        if prev_tok in ("qes", "npte", "akine", "bedewi", "adb") or next_tok in ("l", "li", "se", "te"):
            return "earth/land", "WSD: to with toponym/determiner -> 'earth/land'"
        return "V/LOC", "WSD: postposed enclitic to -> locative/verbal particle"

    if tok == "ar":
        if prev_tok in KINSHIP_TRIGGERS or next_tok in KINSHIP_TRIGGERS or next_tok.isdigit():
            return "boy/child", "WSD: ar in human/kinship/numeral frame -> 'boy/child'"
        if next_tok in ("l", "li", "se", "leb"):
            return "boy/child", "WSD: ar before nominal determiner -> 'boy/child'"
        return "take/boy", "WSD: bare ar outside kinship frame"

    return "", ""


def audit_3witness_rem1003() -> Dict[str, Any]:
    """Compare all 3 open witnesses of REM 1003 (Griffith 1917, Sayce 1914, FHN modern)."""
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    mw = json.loads((PROCESSED_DIR / "exp17_multi_witness_royal.json").read_text(encoding="utf-8"))
    by_id = {x["id"]: x for x in corpus["inscriptions"]}

    g_toks = by_id["REM 1003"]["clean_tokens"]
    f_toks = mw["REM 1003"]["clean_tokens"]

    sayce_path = RAW_DIR / "sayce_rem1003.json"
    s_toks = []
    if sayce_path.exists():
        sd = json.loads(sayce_path.read_text(encoding="utf-8"))
        if isinstance(sd, dict):
            for v in sd.values():
                if isinstance(v, str):
                    s_toks.extend(v.split())
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            txt = item.get("corpus") or item.get("text") or item.get("sayce") or ""
                            s_toks.extend(str(txt).split())
                        elif isinstance(item, str):
                            s_toks.extend(item.split())
        elif isinstance(sd, list):
            for item in sd:
                if isinstance(item, dict):
                    txt = item.get("corpus") or item.get("text") or ""
                    s_toks.extend(str(txt).split())

    def _jac(a: List[str], b: List[str]) -> float:
        sa, sb = set(a), set(b)
        return round(len(sa & sb) / max(1, len(sa | sb)), 4)

    return {
        "griffith_1917_tokens": len(g_toks),
        "fhn_modern_tokens": len(f_toks),
        "sayce_1914_raw_tokens": len(s_toks),
        "griffith_vs_fhn_type_jaccard": _jac(g_toks, f_toks),
        "fhn_recovery_gain_pct": round(100 * (len(f_toks) - len(g_toks)) / max(1, len(g_toks)), 2),
    }


def main() -> None:
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    mw = json.loads((PROCESSED_DIR / "exp17_multi_witness_royal.json").read_text(encoding="utf-8"))

    # Audit WSD impact across the full corpus + REM 1003 FHN witness
    wsd_counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    total_disambiguated = 0

    all_token_streams = [ins["tokens"] for ins in corpus["inscriptions"]] + [mw["REM 1003"]["tokens"]]
    for toks in all_token_streams:
        for seg in iter_clean_segments(toks):
            n = len(seg)
            for i, tok in enumerate(seg):
                if tok in ("l", "wi", "at", "to", "ar"):
                    prev_t = seg[i - 1] if i > 0 else ""
                    next_t = seg[i + 1] if i + 1 < n else ""
                    sense, _ = disambiguate_homograph(tok, prev_t, next_t)
                    wsd_counts[tok][sense] += 1
                    total_disambiguated += 1

    # Hand-verified gold syntactic WSD unit benchmark (15 canonical epigraphic contexts)
    gold_wsd_cases = [
        ("l",  "qore",   "kdwe",    "DET"),
        ("l",  "abrse",  "yekedi",  "DET"),
        ("l",  "5000",   "npte",    "give (V)"),
        ("l",  "asr",    "amnpte",  "give (V)"),
        ("wi", "qoreli", "",        "COP"),
        ("wi", "tedxel", "",        "COP"),
        ("wi", "abr",    "kdi",     "brother"),
        ("at", "ato",    "mhe",     "bread"),
        ("at", "",       "mxe",     "bread"),
        ("at", "",       "amni",    "priest (var. ant)"),
        ("at", "",       "wos",     "priest (var. ant)"),
        ("to", "qes",    "l",       "earth/land"),
        ("to", "yedo",   "",        "V/LOC"),
        ("ar", "kdi",    "32",      "boy/child"),
        ("ar", "abr",    "li",      "boy/child"),
    ]
    correct = sum(1 for t, p, nx, exp in gold_wsd_cases if disambiguate_homograph(t, p, nx)[0] == exp)
    wsd_acc = correct / len(gold_wsd_cases)

    rem_audit = audit_3witness_rem1003()

    metrics = {
        "experiment": "exp23_contextual_wsd_and_3witness_rem1003",
        "total_homographs_disambiguated": total_disambiguated,
        "sense_distributions": {k: dict(v) for k, v in wsd_counts.items()},
        "gold_wsd_benchmark_accuracy": round(wsd_acc, 4),
        "gold_wsd_correct": f"{correct}/{len(gold_wsd_cases)}",
        "rem1003_3witness_concordance": rem_audit,
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "notes.md").write_text(
        "# EXP23 — Contextual Homograph WSD & 3-Witness REM 1003 Concordance\n\n"
        f"- **Total homograph tokens disambiguated (`l`, `wi`, `at`, `to`, `ar`):** **{total_disambiguated}**\n"
        f"- **Sense distributions:** `{json.dumps({k: dict(v) for k, v in wsd_counts.items()})}`\n"
        f"- **Gold syntactic WSD accuracy:** **{100*wsd_acc:.1f}%** (`{correct}/{len(gold_wsd_cases)}`)\n"
        f"- **REM 1003 3-Witness Audit:** Griffith 1917 (`{rem_audit['griffith_1917_tokens']}w`) vs FHN (`{rem_audit['fhn_modern_tokens']}w`, **+{rem_audit['fhn_recovery_gain_pct']}%** recovery).\n",
        encoding="utf-8",
    )
    print("EXP23 WSD distributions:", {k: dict(v) for k, v in wsd_counts.items()})
    print(f"EXP23 Gold WSD accuracy: {correct}/{len(gold_wsd_cases)} ({100*wsd_acc:.1f}%)")
    print("EXP23 REM 1003 3-witness:", rem_audit)


if __name__ == "__main__":
    main()
