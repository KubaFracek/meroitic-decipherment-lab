"""EXP08: Regular Proto-NES Sound-Law & Meroitic Orthographic-Expansion Transducer Ablation.

Tests whether modeling Meroitic alphasyllabic orthography (inherent `/a/` + silent
preconsonantal nasals) and Rilly's (2010) regular Proto-NES consonant correspondences
(`*gʷ -> b`, `*d -> l/d`, `*s -> s/t`, `*kʷ -> q`) genuinely amplifies the Northern East
Sudanic genetic signal WITHOUT inflating unrelated negative controls!

Ablation across 3 modes (`raw` vs `ortho_only` vs `full_sound_laws`) on:
  - Proto/Nile Nubian (`CND`: `pnu`, `fia`, `dgl`)
  - Old Nubian (`CND`: `onw`)
  - Wider NES Sister Branches (`ASJP`: `Nara`, `Taman`, `Nyimang`)
  - Negative Control 1: Basque (`UD-BDT`)
  - Negative Control 2: Finnish (`UD-TDT`)
  - Negative Control 3: Swahili (`UD-Swahili`, Bantu prefixing control)
All evaluated with 1,000 semantic-label permutations + BH-FDR (q < 0.05).
"""

from __future__ import annotations

import collections
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nes_transducer import expand_meroitic_orthography, transduced_similarity
from src.stats_utils import bh_fdr, perm_pvalue, to_phoneme_seq

SEED = 20261215
RAW_DIR = ROOT / "data" / "raw"
CND_DIR = RAW_DIR / "cnd"
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent


# 24 Confirmed Non-Egyptian Meroitic Core Lexemes paired with verified basic vocabulary
# in Basque, Finnish, AND Swahili (3rd unrelated negative control!)
CORE_24_TRICONTROL: List[Dict[str, Any]] = [
    {"meroitic": "kdi",    "concept": "woman",      "cnd_keys": ["woman", "female", "girl"],          "asjp_keys": ["woman", "person"],    "basque": "emakume",  "finnish": "nainen",    "swahili": "mwanamke"},
    {"meroitic": "abr",    "concept": "man",        "cnd_keys": ["man", "male", "husband", "person"], "asjp_keys": ["man", "person"],      "basque": "gizon",    "finnish": "mies",      "swahili": "mwanamume"},
    {"meroitic": "ato",    "concept": "water",      "cnd_keys": ["water", "river"],                   "asjp_keys": ["water"],              "basque": "ur",       "finnish": "vesi",      "swahili": "maji"},
    {"meroitic": "ste",    "concept": "mother",     "cnd_keys": ["mother"],                           "asjp_keys": ["mother"],             "basque": "ama",      "finnish": "aiti",      "swahili": "mama"},
    {"meroitic": "lh",     "concept": "big/great",  "cnd_keys": ["big", "large", "great", "old"],     "asjp_keys": ["big"],                "basque": "handi",    "finnish": "suuri",     "swahili": "kubwa"},
    {"meroitic": "mlo",    "concept": "good",       "cnd_keys": ["good", "sweet", "beautiful"],       "asjp_keys": ["good"],               "basque": "on",       "finnish": "hyva",      "swahili": "zuri"},
    {"meroitic": "mk",     "concept": "god",        "cnd_keys": ["god", "lord", "heaven", "sky"],     "asjp_keys": ["sky", "sun"],         "basque": "jainko",   "finnish": "jumala",    "swahili": "mungu"},
    {"meroitic": "qore",   "concept": "king/ruler", "cnd_keys": ["king", "chief", "lord"],            "asjp_keys": ["chief", "king"],      "basque": "errege",   "finnish": "kuningas",  "swahili": "mfalme"},
    {"meroitic": "ked",    "concept": "kill/slay",  "cnd_keys": ["kill", "slaughter", "beat", "hit"], "asjp_keys": ["kill"],               "basque": "hil",      "finnish": "tappaa",    "swahili": "ua"},
    {"meroitic": "ar",     "concept": "boy/child",  "cnd_keys": ["child", "son", "boy", "born"],      "asjp_keys": ["child", "boy"],       "basque": "haur",     "finnish": "lapsi",     "swahili": "mtoto"},
    {"meroitic": "wide",   "concept": "brother",    "cnd_keys": ["brother", "sibling", "child"],      "asjp_keys": ["brother"],            "basque": "anai",     "finnish": "veli",      "swahili": "ndugu"},
    {"meroitic": "mhe",    "concept": "many/much",  "cnd_keys": ["many", "much", "abundant", "full"], "asjp_keys": ["many", "full"],       "basque": "asko",     "finnish": "paljon",    "swahili": "wingi"},
    {"meroitic": "dm",     "concept": "take/seize", "cnd_keys": ["take", "seize", "catch", "hold"],   "asjp_keys": ["take", "hold"],       "basque": "hartu",    "finnish": "ottaa",     "swahili": "shika"},
    {"meroitic": "are",    "concept": "take/give",  "cnd_keys": ["take", "bring", "give", "receive"], "asjp_keys": ["give", "take"],       "basque": "eman",     "finnish": "antaa",     "swahili": "chukua"},
    {"meroitic": "t",      "concept": "give",       "cnd_keys": ["give", "offer"],                    "asjp_keys": ["give"],               "basque": "eman",     "finnish": "antaa",     "swahili": "toa"},
    {"meroitic": "k",      "concept": "bring/go",   "cnd_keys": ["bring", "come", "go", "enter"],     "asjp_keys": ["come", "go"],         "basque": "ekarri",   "finnish": "tuoda",     "swahili": "leta"},
    {"meroitic": "terike", "concept": "beget/bear", "cnd_keys": ["bear", "give birth", "seed", "son"],"asjp_keys": ["seed", "child"],      "basque": "sortu",    "finnish": "synnyttaa", "swahili": "zaa"},
    {"meroitic": "tedxe",  "concept": "bear/born",  "cnd_keys": ["bear", "give birth", "child"],      "asjp_keys": ["child", "give"],      "basque": "jaio",     "finnish": "syntya",    "swahili": "zaliwa"},
    {"meroitic": "yireqe", "concept": "south",      "cnd_keys": ["south", "upstream", "river"],       "asjp_keys": ["water", "earth"],     "basque": "hego",     "finnish": "etela",     "swahili": "kusini"},
    {"meroitic": "to",     "concept": "earth/land", "cnd_keys": ["earth", "land", "ground", "soil"],  "asjp_keys": ["earth", "land"],      "basque": "lur",      "finnish": "maa",       "swahili": "ardhi"},
    {"meroitic": "sxe",    "concept": "small/child","cnd_keys": ["small", "little", "young"],         "asjp_keys": ["small"],              "basque": "txiki",    "finnish": "pieni",     "swahili": "dogo"},
    {"meroitic": "nob",    "concept": "Nuba/gold",  "cnd_keys": ["gold", "nubian", "yellow", "red"],  "asjp_keys": ["yellow", "red"],      "basque": "urre",     "finnish": "kulta",     "swahili": "dhahabu"},
    {"meroitic": "yer",    "concept": "milk/river", "cnd_keys": ["milk", "river", "drink"],           "asjp_keys": ["drink", "water"],     "basque": "esne",     "finnish": "maito",     "swahili": "maziwa"},
    {"meroitic": "tk",     "concept": "love/respect","cnd_keys": ["love", "want", "wish", "honor"],   "asjp_keys": ["know", "see"],        "basque": "maite",    "finnish": "rakastaa",  "swahili": "penda"},
]


def load_cnd_by_lang() -> Dict[str, List[Dict[str, str]]]:
    lemmas = {r["ID"]: (r.get("Lemma") or "").lower().strip() for r in csv.DictReader((CND_DIR / "LemmaTable.csv").open(encoding="utf-8"))}
    by_lang: Dict[str, List[Dict[str, str]]] = collections.defaultdict(list)
    for r in csv.DictReader((CND_DIR / "WordTable.csv").open(encoding="utf-8")):
        lid = r.get("Languoid_ID", "").strip()
        form = (r.get("Form") or "").strip()
        if not form or len(to_phoneme_seq(form)) < 2:
            continue
        gloss = (r.get("Meaning") or "").strip()
        if not gloss or gloss.lower() == "comment":
            gloss = lemmas.get(r.get("Lemma_ID", ""), "")
        by_lang[lid].append({
            "clean_form": re.sub(r"[\*\-\(\)\[\]\?\.]", "", form).strip(),
            "gloss": gloss.lower(),
            "lemma_gloss": lemmas.get(r.get("Lemma_ID", ""), ""),
        })
    return dict(by_lang)


def load_asjp_wider() -> List[Dict[str, str]]:
    data = json.loads((RAW_DIR / "asjp_nes_forms.json").read_text(encoding="utf-8"))
    out = []
    for f in data["forms"]:
        if f["branch"] not in ("Nara", "Taman", "Nyimang"):
            continue
        raw = f["form"].replace("7", "a").replace("E", "e").replace("3", "e").replace("S", "s").replace("C", "c").replace("N", "n").replace("5", "n").replace("L", "l").replace("T", "t").replace("8", "t").replace("~", "").replace("$", "")
        if len(to_phoneme_seq(raw)) >= 2:
            out.append({"clean_form": raw, "gloss": f["concept"].lower().strip(), "lemma_gloss": ""})
    return out


def match_concept(entries: List[Dict[str, str]], keys: List[str]) -> List[str]:
    hits = []
    for e in entries:
        text = (e["gloss"] + " " + e["lemma_gloss"]).lower()
        toks = set(re.findall(r"[a-z]+", text))
        if any((k in toks) or (len(k) >= 4 and k in text) for k in keys):
            hits.append(e["clean_form"])
    return list(dict.fromkeys(hits))


def eval_mode(
    mode: str,
    families: Dict[str, List[Any]],
    rng: np.random.Generator,
    n_perm: int = 1000,
) -> Dict[str, Any]:
    res = {}
    fkeys = list(families.keys())
    p_vals = []
    for fk in fkeys:
        pairs = families[fk]
        n = len(pairs)
        sim_mat = np.zeros((n, n), dtype=float)
        for i in range(n):
            m_i = pairs[i][0]
            for j in range(n):
                sims = [transduced_similarity(m_i, w, mode=mode) for w in pairs[j][2]]
                sim_mat[i, j] = float(np.mean(sims))
        obs = float(np.mean(np.diag(sim_mat)))
        nulls = [float(np.mean(sim_mat[np.arange(n), rng.permutation(n)])) for _ in range(n_perm)]
        mu, sd = float(np.mean(nulls)), float(np.std(nulls)) or 1e-9
        z = (obs - mu) / sd
        p = perm_pvalue(obs, nulls, alternative="greater")
        p_vals.append(p)
        top3 = sum(1 for i in range(n) if i in np.argsort(-sim_mat[i])[:3]) / n
        res[fk] = {
            "n_concepts": n,
            "obs_sim": round(obs, 4),
            "null_sim": round(mu, 4),
            "delta": round(obs - mu, 4),
            "z_score": round(z, 3),
            "top3_retrieval": round(top3, 4),
            "perm_p": round(p, 6),
        }
    qs = bh_fdr(p_vals)
    for fk, q in zip(fkeys, qs):
        res[fk]["bh_q"] = round(q, 6)
        res[fk]["passes_bh_fdr_005"] = bool(q < 0.05)
    return res


def main() -> None:
    cnd = load_cnd_by_lang()
    asjp_wider = load_asjp_wider()

    onw = cnd.get("onw", [])
    # Full Pan-Nubian (Proto-Nubian + Nile Nubian + Midob + Birgid + Proto-Kordofan)
    pan_nub = cnd.get("pnu", []) + cnd.get("fia", []) + cnd.get("dgl", []) + cnd.get("xnz", []) + cnd.get("mei", []) + cnd.get("pkn", []) + cnd.get("brk", [])
    proto_nile = cnd.get("pnu", []) + cnd.get("fia", []) + cnd.get("dgl", [])

    families: Dict[str, List[Any]] = {
        "proto_nile_nubian_cnd": [],
        "pan_nubian_all8_cnd": [],
        "old_nubian_cnd": [],
        "wider_nes_asjp": [],
        "control_basque": [],
        "control_finnish": [],
        "control_swahili": [],
    }
    for row in CORE_24_TRICONTROL:
        m, c = row["meroitic"], row["concept"]
        for key, src, ks in [
            ("proto_nile_nubian_cnd", proto_nile, row["cnd_keys"]),
            ("pan_nubian_all8_cnd", pan_nub, row["cnd_keys"]),
            ("old_nubian_cnd", onw, row["cnd_keys"]),
            ("wider_nes_asjp", asjp_wider, row["asjp_keys"]),
        ]:
            hits = match_concept(src, ks)
            if hits:
                families[key].append((m, c, hits))
        families["control_basque"].append((m, c, [row["basque"]]))
        families["control_finnish"].append((m, c, [row["finnish"]]))
        families["control_swahili"].append((m, c, [row["swahili"]]))

    rng = np.random.default_rng(SEED)
    ablation = {}
    for mode in ("raw", "ortho_only", "full_sound_laws"):
        ablation[mode] = eval_mode(mode, families, rng, n_perm=1000)

    # Also test Rilly sound-law amplification on the 7 core grammatical suffixes (now incl. Swahili control!)
    suf_bench = [
        ("l",   "l",   "a",   "n",   "m"),
        ("leb", "gou", "ak",  "t",   "wa"),
        ("se",  "n",   "en",  "n",   "wa"),
        ("te",  "lo",  "n",   "ssa", "ni"),
        ("ke",  "ka",  "tik", "sta", "kwa"),
        ("wi",  "a",   "da",  "on",  "ni"),
        ("i",   "o",   "a",   "a",   "e"),
    ]
    suf_res = {}
    for mode in ("raw", "full_sound_laws"):
        m_out = {}
        ps = []
        cols = ["old_nubian", "basque", "finnish", "swahili"]
        for col_idx, lname in enumerate(cols, start=1):
            n = len(suf_bench)
            mat = np.array([[transduced_similarity(suf_bench[i][0], suf_bench[j][col_idx], mode=mode) for j in range(n)] for i in range(n)])
            obs = float(np.mean(np.diag(mat)))
            nulls = [float(np.mean(mat[np.arange(n), rng.permutation(n)])) for _ in range(1000)]
            p = perm_pvalue(obs, nulls, alternative="greater")
            ps.append(p)
            m_out[lname] = {"obs": round(obs, 4), "null": round(float(np.mean(nulls)), 4), "delta": round(obs - float(np.mean(nulls)), 4), "perm_p": round(p, 6)}
        for lname, q in zip(cols, bh_fdr(ps)):
            m_out[lname]["bh_q"] = round(q, 6)
            m_out[lname]["passes_bh_fdr_005"] = bool(q < 0.05)
        suf_res[mode] = m_out

    orth_examples = {row["meroitic"]: expand_meroitic_orthography(row["meroitic"]) for row in CORE_24_TRICONTROL[:12]}

    metrics = {
        "experiment": "exp08_proto_nes_sound_law_transducer",
        "seed": SEED,
        "orthographic_expansion_examples": orth_examples,
        "core_lexicon_ablation": ablation,
        "suffix_ablation": suf_res,
    }
    (PROCESSED_DIR / "exp08_sound_law_ablation.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write concise notes.md
    lines = ["# EXP08 — Proto-NES Regular Sound-Law & Orthographic-Expansion Transducer", ""]
    lines.append("## Core Lexicon Ablation (24 Confirmed Non-Egyptian Meroitic Roots, 1,000 Permutations + BH-FDR)")
    lines.append("| Target Family | Raw `z` (`q`) | Ortho-Only `z` (`q`) | Full Proto-NES Laws `z` (`q`) | Pass? |")
    lines.append("|---|---|---|---|---|")
    for fk in families.keys():
        r = ablation["raw"][fk]
        o = ablation["ortho_only"][fk]
        f = ablation["full_sound_laws"][fk]
        lines.append(f"| `{fk}` | {r['z_score']:+.2f} ({r['bh_q']:.4f}) | {o['z_score']:+.2f} ({o['bh_q']:.4f}) | **{f['z_score']:+.2f} ({f['bh_q']:.4f})** | `{f['passes_bh_fdr_005']}` |")
    (EXP_DIR / "notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=== EXP08 ABLATION (z-score / BH q) ===")
    for fk in families.keys():
        r, o, f = ablation["raw"][fk], ablation["ortho_only"][fk], ablation["full_sound_laws"][fk]
        print(f"  {fk:24s} | raw: z={r['z_score']:+.2f} q={r['bh_q']:.4f} | ortho: z={o['z_score']:+.2f} q={o['bh_q']:.4f} | laws: z={f['z_score']:+.2f} q={f['bh_q']:.4f} pass={f['passes_bh_fdr_005']}")
    print("=== EXP08 SUFFIXES (full_sound_laws) ===")
    for ln, d in suf_res["full_sound_laws"].items():
        print(f"  {ln:12s} delta={d['delta']:+.4f} p={d['perm_p']:.4f} q={d['bh_q']:.4f} pass={d['passes_bh_fdr_005']}")


if __name__ == "__main__":
    main()
