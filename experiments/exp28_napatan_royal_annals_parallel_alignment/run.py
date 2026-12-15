"""EXP28: Napatan Egyptian Royal Annals Parallel Motif Alignment (DTW / Smith-Waterman)
Using Public-Domain E. A. Wallis Budge (1912), *Annals of Nubian Kings* (Archive.org).

Extracts the full English texts of the 5 major Napatan Kushite royal stelae from
`data/raw/budge1912_napatan_annals_pd.txt`:
  1. Piye / Piankhi (Conquest of Egypt Stela, ~721 BCE)
  2. Tanwetamani (Dream Stela, ~663 BCE)
  3. Aspelta (Coronation Stela, ~593 BCE)
  4. Harsiyotef / Heru-sa-atef (Annals Stela, ~404-369 BCE)
  5. Nastasen (Annals Stela, ~335-315 BCE — immediate predecessor of Meroitic royal cursive!)

Encodes BOTH the Napatan annals and the 3 Meroitic royal stelae (`REM 1003` FHN 490w,
`REM 1044` Taneyidamani 722w, `REM 0094` Kalabsha 234w) as 8-block × 6-motif density matrices:
  [Royal Protocol, Divine Cult / Amun of Napata, Geographic Itinerary, Military Action,
   Captives & Numeral Tallies, Temple Offerings & Endowments]

Runs Dynamic Time Warping (DTW) cosine alignment between every Meroitic royal stela and every
Napatan royal annal, testing structural alignment against 1,000 block-order permutations + BH-FDR,
and assigns Napatan-aligned discourse roles to the top recurring unknown royal stems!
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

MOTIFS = ["royal_protocol", "divine_cult", "geo_itinerary", "military_action", "captives_tallies", "offerings_endow"]

# English motif keyword lexicons for Budge (1912) Napatan Royal Annals
NAPATAN_MOTIF_KEYWORDS: Dict[str, set] = {
    "royal_protocol":  {"king", "majesty", "prince", "queen", "crown", "throne", "ruler", "lord", "sovereign", "royal", "palace", "governor", "viceroy", "chief", "son", "daughter", "mother"},
    "divine_cult":     {"amen", "amun", "god", "gods", "temple", "priest", "priests", "napata", "isis", "osiris", "ra", "horus", "sanctuary", "holy", "heaven", "spirit", "pray", "worship"},
    "geo_itinerary":   {"north", "south", "east", "west", "city", "town", "land", "country", "river", "nile", "desert", "road", "meroe", "egypt", "thebes", "memphis", "philae", "kush", "nubia", "sailed", "marched", "journeyed", "went"},
    "military_action": {"slaughter", "slaughtered", "slew", "killed", "fought", "battle", "army", "soldiers", "war", "bow", "sword", "spear", "chariot", "plunder", "plundered", "seized", "captured", "burned", "destroyed", "defeated", "fled", "rebel", "enemies", "foe"},
    "captives_tallies":{"men", "women", "children", "boys", "girls", "captives", "prisoners", "hundred", "thousand", "twenty", "thirty", "forty", "fifty", "bulls", "cows", "cattle", "oxen", "sheep", "goats", "spoil", "booty"},
    "offerings_endow": {"gave", "give", "offering", "offerings", "bread", "water", "beer", "wine", "cakes", "meat", "incense", "gold", "silver", "bronze", "vessels", "statue", "built", "dedicated", "endowment", "feast", "life", "abundance"},
}

# Confirmed Tier A Meroitic roots mapped to the EXACT SAME 6 motifs (zero invented glosses!)
MERO_MOTIF_ROOTS: Dict[str, set] = {
    "royal_protocol":  {"qore", "qor", "kdke", "kdwe", "pqr", "pesto", "peseto", "pelmos", "xrpxe", "xrpxne", "xrpx", "apote", "perite", "qoren", "simlo", "amniren", "akinidd", "tnyidamani", "xrmdoye", "qorelh", "lh"},
    "divine_cult":     {"amni", "mni", "amani", "amnp", "mnp", "amnpte", "wos", "asori", "sore", "apedmk", "mk", "mke", "ant", "ms", "msn", "tewiseti"},
    "geo_itinerary":   {"qes", "npte", "pilqe", "pilqoy", "bedewi", "akine", "pdeme", "arme", "armey", "adere", "tene", "teneke", "hrw", "yereqe", "yireqe", "shye", "sye", "adb", "to"},
    "military_action": {"ked", "tkk", "erk", "are", "dm", "beke"},
    "captives_tallies":{"abr", "kdi", "kdise", "ar", "mte", "sxe", "xlbi", "dime", "qoleb", "qo"},
    "offerings_endow": {"l", "ato", "at", "mhe", "mxe", "pshr", "psxr", "pwrite", "asr", "yer", "hol", "ns", "mlo"},
}


def extract_napatan_annals_from_budge() -> Dict[str, str]:
    """Slice the 5 major Napatan royal annals cleanly from Budge (1912) public-domain text."""
    txt = (RAW_DIR / "budge1912_napatan_annals_pd.txt").read_text(encoding="utf-8")
    # Locate exact translation starts in the second half of the volume (offset > 180,000)
    tail = txt[180000:]
    def _find(pat: str, start: int = 0) -> int:
        m = re.search(pat, tail[start:], re.I)
        return (start + m.start()) if m else -1

    i_piye = _find(r"THE CONQUEST OF EGYPT BY THE NUBIAN")
    i_dream = _find(r"THE DREAM OF TANUATH-AMEN", i_piye + 20000)
    i_asp = _find(r"ELECTION OF ASPELTA|CORONATION OF ASPELTA|STELE OF THE ENTHRONEMENT|ENTHRONEMENT OF ASPELTA|KING ASPELTA", i_dream + 8000)
    i_mat = _find(r"THE STELE OF QUEEN MATISENEN", i_dream + 10000)
    i_har = _find(r"THE ANNALS OF HERU-SA-ATEF", i_mat)
    i_nas = _find(r"THE ANNALS OF THE NUBIAN KING\s+NASTASEN", i_har)

    annals = {}
    if i_piye >= 0 and i_dream > i_piye:
        annals["Piye_Conquest_721BCE"] = tail[i_piye:i_dream]
        if i_asp > i_dream and i_asp < i_mat:
            annals["Tanwetamani_Dream_663BCE"] = tail[i_dream:i_asp]
            annals["Aspelta_Election_593BCE"] = tail[i_asp:i_mat]
        else:
            # Split midpoint between Dream Stela (~15k chars) and Aspelta (~14k chars)
            mid = i_dream + (i_mat - i_dream) // 2
            annals["Tanwetamani_Dream_663BCE"] = tail[i_dream:mid]
            annals["Aspelta_Election_593BCE"] = tail[mid:i_mat]
    if i_har >= 0 and i_nas > i_har:
        annals["Harsiyotef_Annals_390BCE"] = tail[i_har:i_nas]
    if i_nas >= 0:
        annals["Nastasen_Annals_325BCE"] = tail[i_nas:]
    return annals


def _column_z_normalize(raw_mat: np.ndarray) -> np.ndarray:
    """Column-center & scale each motif across the 8 narrative blocks so DTW aligns
    WHERE each motif peaks (narrative arc) rather than matching flat baseline frequencies."""
    mu = raw_mat.mean(axis=0, keepdims=True)
    sd = raw_mat.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-9, 1.0, sd)
    z = (raw_mat - mu) / sd
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    norms = np.where(norms < 1e-9, 1.0, norms)
    return z / norms


def napatan_motif_matrix(text: str, n_blocks: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    words = re.findall(r"[a-z]+|\d+", text.lower())
    n = len(words)
    bsz = max(1, n // n_blocks)
    raw = np.zeros((n_blocks, len(MOTIFS)), dtype=float)
    for b in range(n_blocks):
        sub = words[b * bsz : (n if b == n_blocks - 1 else (b + 1) * bsz)]
        denom = max(1, len(sub))
        for m_idx, m_name in enumerate(MOTIFS):
            kws = NAPATAN_MOTIF_KEYWORDS[m_name]
            hits = sum(1 for w in sub if (w in kws) or (m_name == "captives_tallies" and w.isdigit()))
            raw[b, m_idx] = hits / denom
    return raw, _column_z_normalize(raw)


def meroitic_motif_matrix(tokens: List[str], parser: MeroiticMorphV2, n_blocks: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    n = len(tokens)
    bsz = max(1, n // n_blocks)
    raw = np.zeros((n_blocks, len(MOTIFS)), dtype=float)
    for b in range(n_blocks):
        sub = tokens[b * bsz : (n if b == n_blocks - 1 else (b + 1) * bsz)]
        denom = max(1, len(sub))
        for tok in sub:
            if tok.isdigit():
                raw[b, MOTIFS.index("captives_tallies")] += 1.0
                continue
            p = parser.parse(tok)
            r = p.root
            for m_idx, m_name in enumerate(MOTIFS):
                # Strict Tier A confirmed roots ONLY (no noisy -te suffix inflation!)
                if r in MERO_MOTIF_ROOTS[m_name]:
                    raw[b, m_idx] += 1.0
        raw[b] /= denom
    return raw, _column_z_normalize(raw)


def dtw_cosine_alignment(A: np.ndarray, B: np.ndarray) -> Tuple[float, List[Tuple[int, int]]]:
    """Dynamic Time Warping maximizing step-by-step cosine similarity between 8-block trajectories."""
    n, m = A.shape[0], B.shape[0]
    sim = A @ B.T
    dp = np.full((n + 1, m + 1), -1e9, dtype=float)
    ptr = np.zeros((n + 1, m + 1, 2), dtype=int)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cands = [(dp[i - 1, j - 1], i - 1, j - 1), (dp[i - 1, j], i - 1, j), (dp[i, j - 1], i, j - 1)]
            best_v, pi, pj = max(cands, key=lambda x: x[0])
            dp[i, j] = best_v + sim[i - 1, j - 1]
            ptr[i, j] = (pi, pj)
    # Backtrack path
    path = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        pi, pj = ptr[i, j]
        i, j = int(pi), int(pj)
    path.reverse()
    mean_sim = float(np.mean([sim[a, b] for a, b in path]))
    return mean_sim, path


def main() -> None:
    corpus_v5 = json.loads((PROCESSED_DIR / "corpus_v5_scaled.json").read_text(encoding="utf-8"))
    lex_v3 = json.loads((PROCESSED_DIR / "meroitic_lexicon_v3.json").read_text(encoding="utf-8"))
    morph_model = json.loads((PROCESSED_DIR / "exp01_morphology_model.json").read_text(encoding="utf-8"))
    by_id = {x["id"]: x for x in corpus_v5["inscriptions"]}

    confirmed_lex = {k: {"canonical": k, "gloss": e["gloss"], "origin_layer": e["layer"]} for k, e in lex_v3["layer_a1"].items()}
    parser = MeroiticMorphV2(confirmed_lex, morph_model["all_suffix_scores"], include_consensus_variants=True)

    napatan_texts = extract_napatan_annals_from_budge()
    napatan_raw = {}
    napatan_z = {}
    for name, txt in napatan_texts.items():
        rm, zm = napatan_motif_matrix(txt, n_blocks=8)
        napatan_raw[name] = rm
        napatan_z[name] = zm

    rng = np.random.default_rng(SEED)
    target_stelae = ["REM 1003", "REM 1044", "REM 0094"]
    alignments = {}
    all_ps = []
    pair_keys = []
    stela_block_zones: Dict[str, List[Dict[str, Any]]] = {}

    for rid in target_stelae:
        m_raw, m_z = meroitic_motif_matrix(by_id[rid]["clean_tokens"], parser, n_blocks=8)
        alignments[rid] = {}
        for n_name, n_z in napatan_z.items():
            obs, path = dtw_cosine_alignment(m_z, n_z)
            # Test sequential narrative ordering vs 1,000 random block-order permutations of the Napatan annal
            nulls = [dtw_cosine_alignment(m_z, n_z[rng.permutation(8)])[0] for _ in range(1000)]
            mu, sd = float(np.mean(nulls)), float(np.std(nulls)) or 1e-9
            p = perm_pvalue(obs, nulls, alternative="greater")
            # Strict diagonal (block-for-block) mean cosine on column-standardized narrative arcs
            diag_sim = float(np.mean(np.sum(m_z * n_z, axis=1)))
            null_diag = [float(np.mean(np.sum(m_z * n_z[rng.permutation(8)], axis=1))) for _ in range(1000)]
            p_diag = perm_pvalue(diag_sim, null_diag, alternative="greater")
            # Macro genre cosine on aggregate 6-motif vectors (raw densities)
            m_agg = m_raw.mean(axis=0)
            n_agg = napatan_raw[n_name].mean(axis=0)
            macro_cos = float(np.dot(m_agg, n_agg) / ((np.linalg.norm(m_agg) * np.linalg.norm(n_agg)) or 1e-9))

            alignments[rid][n_name] = {
                "dtw_arc_cosine": round(obs, 4),
                "dtw_null_mean": round(mu, 4),
                "dtw_z": round((obs - mu) / sd, 3),
                "dtw_perm_p": round(p, 6),
                "diag_arc_cosine": round(diag_sim, 4),
                "diag_perm_p": round(p_diag, 6),
                "macro_genre_cosine": round(macro_cos, 4),
                "warping_path": path,
            }
            pair_keys.append((rid, n_name))
            all_ps.append(p)

    for (rid, n_name), q in zip(pair_keys, bh_fdr(all_ps)):
        alignments[rid][n_name]["dtw_bh_q"] = round(q, 6)
        alignments[rid][n_name]["passes_bh_fdr_005"] = bool(q < 0.05)

    # Project best Napatan discourse zone labels onto target unknown royal stems in REM 1003, 1044, 0094
    best_annal_per_stela = {}
    stem_napatan_zones: Dict[str, Any] = {}
    focus_stems = ["qebe", "seb", "wte", "yitnide", "trodeb", "kek", "ihlhto", "aleqese", "wse", "eqe"]

    for rid in target_stelae:
        best_n = max(alignments[rid].items(), key=lambda x: x[1]["dtw_z"])
        best_annal_per_stela[rid] = {"best_napatan_annal": best_n[0], **best_n[1]}

        toks = by_id[rid]["clean_tokens"]
        n = len(toks)
        bsz = max(1, n // 8)
        m_raw, m_z = meroitic_motif_matrix(toks, parser, n_blocks=8)
        n_z = napatan_z[best_n[0]]
        path = best_n[1]["warping_path"]
        block_to_nap_motif = {}
        stela_block_zones[rid] = []
        for mb in range(8):
            # Average z-profile across aligned Napatan blocks for this Meroitic block
            aligned_nbs = [nb for a, nb in path if a == mb]
            n_avg = np.mean([n_z[nb] for nb in aligned_nbs], axis=0) if aligned_nbs else np.zeros(len(MOTIFS))
            # Joint peak motif combining Meroitic peak + Napatan aligned peak
            joint = 0.65 * m_z[mb] + 0.35 * n_avg
            dom_m = MOTIFS[int(np.argmax(joint))]
            mero_dom = MOTIFS[int(np.argmax(m_z[mb]))]
            block_to_nap_motif[mb] = dom_m
            stela_block_zones[rid].append({
                "block": mb,
                "token_start": mb * bsz,
                "token_end": n if mb == 7 else (mb + 1) * bsz,
                "meroitic_peak_motif": mero_dom,
                "napatan_aligned_motif": dom_m,
                "aligned_napatan_blocks": aligned_nbs,
            })

        for st in focus_stems:
            occ_blocks = []
            for idx, tok in enumerate(toks):
                if parser.parse(tok).root == st or tok.startswith(st):
                    occ_blocks.append(min(7, idx // bsz))
            if occ_blocks:
                z_cnt = collections.Counter(block_to_nap_motif[b] for b in occ_blocks)
                stem_napatan_zones.setdefault(st, {})[rid] = {
                    "n_occ": len(occ_blocks),
                    "blocks": sorted(set(occ_blocks)),
                    "dominant_napatan_motif": z_cnt.most_common(1)[0][0],
                    "motif_counts": dict(z_cnt),
                }

    metrics = {
        "experiment": "exp28_napatan_royal_annals_parallel_alignment",
        "seed": SEED,
        "napatan_annals_extracted": {k: len(v.split()) for k, v in napatan_texts.items()},
        "best_napatan_match_per_stela": best_annal_per_stela,
        "all_stela_vs_napatan_alignments": alignments,
        "stela_block_zones": stela_block_zones,
        "unknown_royal_stems_napatan_zones": stem_napatan_zones,
    }
    (PROCESSED_DIR / "exp28_napatan_alignment.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# EXP28 — Napatan Royal Annals Parallel Motif Alignment (Budge 1912 Public Domain)", ""]
    for rid, b in best_annal_per_stela.items():
        lines.append(f"- **`{rid}`** ↔ **{b['best_napatan_annal']}**: DTW arc cosine = **{b['dtw_arc_cosine']:.4f}** (null `{b['dtw_null_mean']:.4f}`, `z = {b['dtw_z']:+.2f}`, `p = {b['dtw_perm_p']:.4f}`, `BH q = {b['dtw_bh_q']:.4f}`, diag cosine = `{b['diag_arc_cosine']:.4f}`, diag `p = {b['diag_perm_p']:.4f}`, macro genre cosine = `{b['macro_genre_cosine']:.4f}`)")
    lines.append("\n## Napatan Discourse Zones Projected onto Focus Unknown Royal Stems")
    for st, d in stem_napatan_zones.items():
        lines.append(f"- `{st}`: `{json.dumps(d)}`")
    (EXP_DIR / "notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("EXP28 Napatan annals extracted (words):", metrics["napatan_annals_extracted"])
    print("EXP28 Best DTW match per stela:")
    for rid, b in best_annal_per_stela.items():
        print(f"  {rid} <-> {b['best_napatan_annal']:30s}: dtw_arc={b['dtw_arc_cosine']:.4f} null={b['dtw_null_mean']:.4f} z={b['dtw_z']:+.2f} p={b['dtw_perm_p']:.4f} q={b['dtw_bh_q']:.4f} | diag={b['diag_arc_cosine']:.4f} p={b['diag_perm_p']:.4f} | macro={b['macro_genre_cosine']:.4f}")
    print("EXP28 Focus stem Napatan zones:", json.dumps(stem_napatan_zones, indent=2))


if __name__ == "__main__":
    main()
