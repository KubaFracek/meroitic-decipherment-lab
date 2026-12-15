"""EXP11: POS-Constrained Pan-Nubian Sound-Law Joint Decipherment vs. Basque, Finnish & Swahili Controls.

Directly attacks the EXP04 Test 3 wall by combining TWO Wave 2 breakthroughs:
  1. Multi-branch High-Signal Pan-Nubian (`pnu`, `dgl`, `fia`, `xnz`, `mei` — the 5 branches
     identified in EXP09 with z = +1.64..+2.51, replacing medieval Christian `onw` alone!)
     scored with our EXP08 Proto-NES Sound-Law Transducer (`full_sound_laws`).
  2. Syntactic POS-Slot Constraining: Meroitic recurring unknown royal stems (`freq >= 3`)
     are classified purely from their Meroitic affix paradigm into `VERB` vs `NOUN`, and
     matched ONLY against Pan-Nubian `VERB` vs `NOUN` concepts (`CND LemmaTable.csv Part_Of_Speech`).
  3. Identical POS-constrained, sound-law-transduced, size- & length-matched negative controls
     from Basque (`UD-BDT` VERB/NOUN), Finnish (`UD-TDT` VERB/NOUN), and Swahili (`UD` VERB/NOUN),
     with a strict global negative-control gate + 1,000 permutations + BH-FDR (q < 0.05).
"""

from __future__ import annotations

import collections
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_morph_v2 import MeroiticMorphV2, MEROITIC_PREFIXES
from src.nes_transducer import transduced_similarity
from src.stats_utils import bh_fdr, perm_pvalue, to_phoneme_seq

SEED = 20261215
RAW_DIR = ROOT / "data" / "raw"
CND_DIR = RAW_DIR / "cnd"
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent

HIGH_SIGNAL_NUBIAN_LANGS = ("pnu", "dgl", "fia", "xnz", "mei")
VERBAL_SUFFIXES = {"bhe", "bxe", "bxte", "bhte", "bto", "he", "xe", "kete", "to", "wi", "lowi", "liwi", "kwi"}
NOMINAL_SUFFIXES = {"l", "li", "le", "lo", "leb", "lb", "se", "s", "lse", "te", "yte", "ke"}


def load_pan_nubian_concepts_by_pos() -> Dict[str, List[Dict[str, Any]]]:
    """Group CND Pan-Nubian (pnu/dgl/fia/xnz/mei) entries by Concepticon Lemma_ID and POS (verb / noun)."""
    lemma_meta = {}
    for r in csv.DictReader((CND_DIR / "LemmaTable.csv").open(encoding="utf-8")):
        pos = (r.get("Part_Of_Speech") or "").lower().strip()
        gloss = (r.get("Lemma") or "").strip()
        low_g = gloss.lower()
        if not low_g or pos == "pronoun":
            continue
        if "verb" in pos or low_g.startswith("to "):
            p = "VERB"
        elif "adj" in pos:
            continue
        else:
            p = "NOUN"
        lemma_meta[r["ID"]] = {"lemma_id": r["ID"], "gloss": gloss, "pos": p}

    by_lemma: Dict[str, Dict[str, List[str]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader((CND_DIR / "WordTable.csv").open(encoding="utf-8")):
        lid = r.get("Languoid_ID", "").strip()
        lem_id = r.get("Lemma_ID", "").strip()
        if lid not in HIGH_SIGNAL_NUBIAN_LANGS or lem_id not in lemma_meta:
            continue
        form = re.sub(r"[\*\-\(\)\[\]\?\.]", "", (r.get("Form") or "").strip()).strip()
        if len(to_phoneme_seq(form)) >= 3:
            by_lemma[lem_id][lid].append(form)

    out: Dict[str, List[Dict[str, Any]]] = {"VERB": [], "NOUN": []}
    for lem_id, lang_map in by_lemma.items():
        # Require attestation in >= 2 high-signal Nubian branches to suppress single-dialect noise!
        if len(lang_map) < 2:
            continue
        meta = lemma_meta[lem_id]
        # Representative mean phoneme length across branches
        all_forms = [w for ws in lang_map.values() for w in ws]
        mean_len = int(round(float(np.mean([len(to_phoneme_seq(w)) for w in all_forms]))))
        out[meta["pos"]].append({
            "lemma_id": lem_id,
            "gloss": meta["gloss"],
            "pos": meta["pos"],
            "branch_forms": dict(lang_map),
            "n_branches": len(lang_map),
            "mean_len": mean_len,
        })
    return out


def load_ud_by_pos(path: Path, limit_per_pos: int = 1200) -> Dict[str, List[str]]:
    counts: Dict[str, collections.Counter] = {"VERB": collections.Counter(), "NOUN": collections.Counter()}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4 or "-" in parts[0] or "." in parts[0]:
                continue
            lemma = parts[2].lower().strip()
            upos = parts[3].strip()
            if upos in ("VERB", "NOUN") and re.fullmatch(r"[a-zäöüáéíóúñ]+", lemma) and 3 <= len(to_phoneme_seq(lemma)) <= 10:
                counts[upos][lemma] += 1
    return {p: [w for w, _ in counts[p].most_common(limit_per_pos)] for p in ("VERB", "NOUN")}


def score_mero_vs_concept(mero_stem: str, branch_forms: Dict[str, List[str]]) -> float:
    """Multi-branch Pan-Nubian consensus similarity under EXP08 Proto-NES sound laws."""
    b_scores = []
    for forms in branch_forms.values():
        b_scores.append(float(np.mean([transduced_similarity(mero_stem, w, mode="full_sound_laws") for w in forms])))
    return float(np.mean(b_scores)) if b_scores else 0.0


def build_matched_control_concepts(
    target_concepts: List[Dict[str, Any]],
    eu_pool: List[str],
    fi_pool: List[str],
    sw_pool: List[str],
    rng: np.random.Generator,
) -> Tuple[List[List[str]], List[List[str]], List[List[str]]]:
    """Create size-, length-, AND multi-branch-matched control concept pools for Basque, Finnish, and Swahili.

    Notice: Pan-Nubian averages across `k` closely related Nubian cognates (`k = n_branches`).
    For a strictly fair negative control, a 1-language control has variance = 1 word, which can have
    a HIGHER max than a multi-branch average! So we test BOTH:
      (a) single-word matched Basque / Finnish / Swahili (strictest upper bound), AND
      (b) multi-word matched synthetic pseudo-branches of size k.
    Here we return length-matched single-word pools (most conservative against false positives!)
    plus a 3-language unrelated consensus pool (Basque + Finnish + Swahili averaged per concept,
    matching multi-branch averaging!).
    """
    def _match_one(pool: List[str]) -> List[str]:
        by_len = collections.defaultdict(list)
        for w in pool:
            by_len[len(to_phoneme_seq(w))].append(w)
        avail = sorted(by_len.keys())
        used: Set[str] = set()
        out = []
        for c in target_concepts:
            L = c["mean_len"]
            chosen = None
            for near_L in sorted(avail, key=lambda x: abs(x - L)):
                cand = [w for w in by_len[near_L] if w not in used]
                if cand:
                    chosen = str(cand[int(rng.integers(0, len(cand)))])
                    break
            if not chosen and pool:
                chosen = str(pool[int(rng.integers(0, len(pool)))])
            if chosen:
                used.add(chosen)
                out.append([chosen])
        return out

    return _match_one(eu_pool), _match_one(fi_pool), _match_one(sw_pool)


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

    # Extract recurring UNKNOWN stems from blind_test_royal and classify POS purely from Meroitic morphology
    stem_freq = collections.Counter()
    stem_pos_votes: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    stem_forms: Dict[str, Set[str]] = collections.defaultdict(set)
    stem_stelae: Dict[str, Set[str]] = collections.defaultdict(set)

    for rid in splits["blind_test_royal"]:
        ins = by_id[rid]
        for tok in ins["clean_tokens"]:
            p = parser.parse(tok)
            if p.match_type not in ("morph_suffix_only", "bare_unknown"):
                continue
            st = p.root
            # Also peel verbal prefix if remaining stem >= 3 (exposing true verbal root!)
            pref_hit = False
            for pref in ("ye", "yi", "ps", "te"):
                if st.startswith(pref) and len(st) - len(pref) >= 3:
                    st = st[len(pref):]
                    pref_hit = True
                    break
            if len(to_phoneme_seq(st)) < 3:
                continue
            stem_freq[st] += 1
            stem_forms[st].add(tok)
            stem_stelae[st].add(rid)
            if pref_hit or any(s in VERBAL_SUFFIXES for s in p.suffixes):
                stem_pos_votes[st]["VERB"] += 1
            elif any(s in NOMINAL_SUFFIXES for s in p.suffixes):
                stem_pos_votes[st]["NOUN"] += 1
            else:
                stem_pos_votes[st]["NOUN"] += 0.5  # default weak nominal prior if bare

    pan_by_pos = load_pan_nubian_concepts_by_pos()
    eu_pos = load_ud_by_pos(RAW_DIR / "eu_bdt-ud-train.conllu")
    fi_pos = load_ud_by_pos(RAW_DIR / "fi_tdt-ud-train.conllu")
    sw_pos = load_ud_by_pos(RAW_DIR / "sw_ud-control.conllu", limit_per_pos=500)

    rng = np.random.default_rng(SEED)

    pos_results = {}
    all_candidates = []

    for pos_tag in ("VERB", "NOUN"):
        target_stems = [
            st for st, freq in stem_freq.most_common()
            if freq >= 3 and stem_pos_votes[st].most_common(1)[0][0] == pos_tag
        ]
        concepts = pan_by_pos[pos_tag]
        if not target_stems or not concepts:
            continue

        eu_c, fi_c, sw_c = build_matched_control_concepts(concepts, eu_pos[pos_tag], fi_pos[pos_tag], sw_pos[pos_tag], rng)
        # 3-language unrelated consensus control (averages Basque + Finnish + Swahili per concept to match multi-branch averaging!)
        tri_ctrl_concepts = [
            {"eu": eu_c[k][0], "fi": fi_c[k][0], "sw": sw_c[k][0]}
            for k in range(len(concepts))
        ]

        pan_bests, eu_bests, fi_bests, tri_bests = [], [], [], []
        pos_cands = []

        # Precompute unrelated POS pool for 1,000-lexicon extreme-value test (size = len(concepts))
        # Each simulated null concept averages 3 unrelated words (matching Pan-Nubian multi-branch averaging)
        # AND we also test against single-word Basque & Finnish!
        ctrl_pool = list(dict.fromkeys(eu_pos[pos_tag][:400] + fi_pos[pos_tag][:400]))
        n_conc = len(concepts)

        for st in target_stems:
            scored_pan = [(c, score_mero_vs_concept(st, c["branch_forms"])) for c in concepts]
            best_c, best_pan_s = max(scored_pan, key=lambda x: x[1])

            best_eu_s = max(transduced_similarity(st, w[0], mode="full_sound_laws") for w in eu_c)
            best_fi_s = max(transduced_similarity(st, w[0], mode="full_sound_laws") for w in fi_c)
            best_tri_s = max(
                float(np.mean([
                    transduced_similarity(st, tc["eu"], mode="full_sound_laws"),
                    transduced_similarity(st, tc["fi"], mode="full_sound_laws"),
                    transduced_similarity(st, tc["sw"], mode="full_sound_laws"),
                ]))
                for tc in tri_ctrl_concepts
            )

            pan_bests.append(best_pan_s)
            eu_bests.append(best_eu_s)
            fi_bests.append(best_fi_s)
            tri_bests.append(best_tri_s)

            # 1,000-iteration multi-branch-matched extreme-value null (each null concept averages 3 unrelated words)
            pool_sims = np.array([transduced_similarity(st, w, mode="full_sound_laws") for w in ctrl_pool], dtype=float)
            # Draw (1000, n_conc, 3) indices -> mean over 3 -> max over n_conc
            draws = pool_sims[rng.integers(0, len(pool_sims), size=(1000, n_conc, 3))].mean(axis=2)
            null_maxes = draws.max(axis=1)
            p_tri = perm_pvalue(best_pan_s, null_maxes, alternative="greater")

            pos_cands.append({
                "meroitic_stem": st,
                "pos_slot": pos_tag,
                "royal_freq": int(stem_freq[st]),
                "stelae": sorted(stem_stelae[st]),
                "sample_forms": sorted(stem_forms[st])[:4],
                "best_pan_nubian_gloss": best_c["gloss"],
                "best_pan_nubian_branches": {k: v[0] for k, v in best_c["branch_forms"].items()},
                "pan_nubian_consensus_sim": round(best_pan_s, 4),
                "tri_control_consensus_sim": round(best_tri_s, 4),
                "single_basque_sim": round(best_eu_s, 4),
                "single_finnish_sim": round(best_fi_s, 4),
                "null_tri_max_mean": round(float(np.mean(null_maxes)), 4),
                "perm_p_vs_tri_null": round(p_tri, 6),
            })

        # Paired global permutation tests: Pan-Nubian consensus vs 3-lang control consensus, vs single Basque, vs single Finnish
        def _paired(a: List[float], b: List[float]) -> Dict[str, Any]:
            diff = np.array(a) - np.array(b)
            obs = float(np.mean(diff))
            nulls = [float(np.mean(diff * rng.choice([-1.0, 1.0], size=len(diff)))) for _ in range(1000)]
            return {
                "mean_pan_nubian": round(float(np.mean(a)), 4),
                "mean_control": round(float(np.mean(b)), 4),
                "diff": round(obs, 4),
                "perm_p": round(perm_pvalue(obs, nulls, alternative="greater"), 6),
            }

        vs_tri = _paired(pan_bests, tri_bests)
        vs_eu = _paired(pan_bests, eu_bests)
        vs_fi = _paired(pan_bests, fi_bests)
        qg = bh_fdr([vs_tri["perm_p"], vs_eu["perm_p"], vs_fi["perm_p"]])
        vs_tri["bh_q"], vs_eu["bh_q"], vs_fi["bh_q"] = round(qg[0], 6), round(qg[1], 6), round(qg[2], 6)

        qs = bh_fdr([c["perm_p_vs_tri_null"] for c in pos_cands])
        for c, q in zip(pos_cands, qs):
            c["bh_q_vs_tri_null"] = round(q, 6)
            # Require beating BOTH the multi-branch null (q < 0.05) AND both single-language controls (Basque & Finnish)!
            c["beats_all_controls_and_fdr"] = bool(
                q < 0.05 and c["pan_nubian_consensus_sim"] > max(c["single_basque_sim"], c["single_finnish_sim"])
            )

        pos_cands.sort(key=lambda x: (x["bh_q_vs_tri_null"], -x["pan_nubian_consensus_sim"]))
        strict_survivors = [c for c in pos_cands if c["beats_all_controls_and_fdr"]]
        global_tri_gate = bool(vs_tri["diff"] > 0 and vs_tri["bh_q"] < 0.05)
        global_single_gate = bool(vs_eu["diff"] > 0 and vs_eu["bh_q"] < 0.05 and vs_fi["diff"] > 0 and vs_fi["bh_q"] < 0.05)

        pos_results[pos_tag] = {
            "n_unknown_royal_stems": len(target_stems),
            "n_pan_nubian_concepts": n_conc,
            "vs_3lang_consensus_control": vs_tri,
            "vs_single_basque_control": vs_eu,
            "vs_single_finnish_control": vs_fi,
            "passes_multi_branch_global_gate": global_tri_gate,
            "passes_single_word_global_gate": global_single_gate,
            "n_strict_survivors_beating_basque_finnish_and_fdr": len(strict_survivors),
            "strict_survivors": strict_survivors[:12],
            "top_8_audit": pos_cands[:8],
        }
        all_candidates.extend(strict_survivors)

    metrics = {
        "experiment": "exp11_pos_constrained_joint_decipherment",
        "seed": SEED,
        "pos_constrained_results": pos_results,
        "total_strict_survivors_across_pos": len(all_candidates),
    }
    (PROCESSED_DIR / "exp11_pos_joint_results.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# EXP11 — POS-Constrained Pan-Nubian Sound-Law Joint Decipherment", ""]
    for pos_tag, r in pos_results.items():
        vt, ve, vf = r["vs_3lang_consensus_control"], r["vs_single_basque_control"], r["vs_single_finnish_control"]
        lines.append(f"## POS Slot: `{pos_tag}` ({r['n_unknown_royal_stems']} unknown royal stems vs {r['n_pan_nubian_concepts']} Pan-Nubian concepts)")
        lines.append(f"- vs. 3-Language Control Consensus (Basque+Finnish+Swahili): Pan-Nubian = **{vt['mean_pan_nubian']:.4f}** vs Control = **{vt['mean_control']:.4f}** (`diff = {vt['diff']:+.4f}`, `BH q = {vt['bh_q']:.4f}`)")
        lines.append(f"- vs. Single-Word Basque: `{ve['diff']:+.4f}` (`BH q = {ve['bh_q']:.4f}`) | vs. Single-Word Finnish: `{vf['diff']:+.4f}` (`BH q = {vf['bh_q']:.4f}`)")
        lines.append(f"- Strict survivors beating multi-branch BH-FDR (`q < 0.05`) AND both single-word Basque & Finnish: **{r['n_strict_survivors_beating_basque_finnish_and_fdr']}**")
        lines.append("")
    (EXP_DIR / "notes.md").write_text("\n".join(lines), encoding="utf-8")

    for pos_tag, r in pos_results.items():
        print(f"=== EXP11 {pos_tag} (n_stems={r['n_unknown_royal_stems']}, n_concepts={r['n_pan_nubian_concepts']}) ===")
        print("  vs 3-lang consensus:", r["vs_3lang_consensus_control"])
        print("  vs single Basque:   ", r["vs_single_basque_control"])
        print("  vs single Finnish:  ", r["vs_single_finnish_control"])
        print("  strict survivors:", r["n_strict_survivors_beating_basque_finnish_and_fdr"])
        for c in r["strict_survivors"][:6]:
            print(f"    SURVIVOR: {c['meroitic_stem']:10s} ({c['pos_slot']}, n={c['royal_freq']}) -> '{c['best_pan_nubian_gloss']}' pan={c['pan_nubian_consensus_sim']:.3f} tri={c['tri_control_consensus_sim']:.3f} eu={c['single_basque_sim']:.3f} fi={c['single_finnish_sim']:.3f} q={c['bh_q_vs_tri_null']:.4f}")


if __name__ == "__main__":
    main()
