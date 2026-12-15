"""EXP19: Definitive Blind Scholarly Conflict Trial (Adjudicating Disputed, Proposed & Single-Scholar
Meroitic Meanings from Rilly 2003 / Griffith / Millet / Hofmann).

Modeled directly on the Khitan `exp19` 5-Conflict Trial (Róna-Tas 2026):
Takes every contested/single-scholar entry quarantined in `EXP17` (`meroitic_lexicon_v3.json ->
quarantined_scholarly_trial`) and evaluates it objectively across THREE independent channels:
  1. **Channel 1 — Corpus Affix / POS Paradigm Verification:** Does its attested morphological
     behavior in the clean 397-inscription corpus (verbal affixes vs nominal determiners vs
     locatives vs titles) agree with the proposed scholarly grammatical class?
  2. **Channel 2 — Clean PPMI-SVD Distributional Neighborhood (`EXP13`):** Does the headword's
     zero-augmentation distributional vector place its proposed semantic category (`title`,
     `kinship`, `verb`, `place`, `deity`, `noun_adj`) in Top-2 among all 6 categories?
  3. **Channel 3 — Cross-Lingual Phonological Corroboration (`EXP16` EM Pan-Nubian OR `EXP03`
     Egyptian/Demotic):** Does the proposed gloss match its Pan-Nubian concept better than 95%
     of random Pan-Nubian concepts (`perm p < 0.05`) OR match a calibrated Egyptian loanword?

Grades every contested entry strictly:
  - `CORROBORATED_MULTI_SIGNAL`: ≥ 2 independent channels corroborate (zero contradictions)
  - `MORPH_CONSISTENT_SEMANTICS_OPEN`: grammatical slot confirmed, lexical semantics unverified
  - `INSUFFICIENT_CORPUS_ATTESTATION`: < 3 occurrences in open corpus
  - `CONFLICT_MISMATCH`: observed morphological/distributional evidence contradicts proposed class
"""

from __future__ import annotations

import collections
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_morph_v2 import MeroiticMorphV2
from src.stats_utils import bh_fdr, perm_pvalue, to_phoneme_seq
from experiments.exp13_ppmi_svd_semantic_propagation.run import build_clean_ppmi_svd
from experiments.exp16_em_position_weighted_nes.run import position_weighted_nes_similarity
from experiments.exp18_four_channel_joint_decipherment.run import load_domain_tagged_pan_nubian, load_em_bonuses

SEED = 20261215
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent

VERBAL_SUFS = {"bhe", "bxe", "bxte", "bhte", "bto", "he", "xe", "kete", "to", "wi", "lowi", "liwi", "kwi"}
NOMINAL_SUFS = {"l", "li", "le", "lo", "leb", "lb", "se", "s", "lse"}
LOCATIVE_SUFS = {"te", "yte", "ke"}


def map_kind_to_field(kind: str) -> str:
    k = kind.lower()
    if "title" in k:
        return "title"
    if "verb" in k:
        return "verb"
    if "place" in k or "toponym" in k:
        return "place"
    if "god" in k or "deity" in k:
        return "deity"
    if "kin" in k:
        return "kinship"
    return "noun_adj"


def main() -> None:
    corpus = json.loads((PROCESSED_DIR / "meroitic_corpus.json").read_text(encoding="utf-8"))
    lex_base = json.loads((PROCESSED_DIR / "meroitic_known_lexicon.json").read_text(encoding="utf-8"))
    lex_v3 = json.loads((PROCESSED_DIR / "meroitic_lexicon_v3.json").read_text(encoding="utf-8"))
    morph_model = json.loads((PROCESSED_DIR / "exp01_morphology_model.json").read_text(encoding="utf-8"))
    egy_cal = json.loads((PROCESSED_DIR / "exp03_egyptian_calibration.json").read_text(encoding="utf-8"))

    em_bonuses = load_em_bonuses()
    pan_concepts = load_domain_tagged_pan_nubian()
    egy_pass = {c["meroitic"]: c for c in egy_cal["blind_screening"]["passing_candidates"]}

    confirmed_lex = {e["canonical"]: e for e in lex_base["lexical_entries"]}
    for e in lex_base["lexical_entries"]:
        for v in e.get("variants", []):
            confirmed_lex.setdefault(v, e)
    parser = MeroiticMorphV2(confirmed_lex, morph_model["all_suffix_scores"], include_consensus_variants=True)

    # Build clean PPMI-SVD centroids from confirmed Layer A1 lexicon ONLY (zero leakage from contested entries!)
    vocab, emb, _ = build_clean_ppmi_svd(corpus["inscriptions"], parser, min_freq=2, window=2, dim=24)
    v2i = {w: i for i, w in enumerate(vocab)}

    cat_map = {"deity": "deity", "title": "title", "kinship": "kinship", "place": "place", "verb": "verb", "noun": "noun_adj", "adjective": "noun_adj"}
    centroids = {}
    for target_c in ("deity", "title", "kinship", "place", "verb", "noun_adj"):
        vecs = [emb[v2i[e["canonical"]]] for e in lex_base["lexical_entries"] if cat_map.get(e["category"]) == target_c and e["canonical"] in v2i]
        if vecs:
            cent = np.mean(vecs, axis=0)
            centroids[target_c] = cent / (np.linalg.norm(cent) + 1e-9)

    # Collect surface morphology statistics across all 397 inscriptions
    stem_freq = collections.Counter()
    stem_sufs = collections.defaultdict(collections.Counter)
    stem_prefs = collections.defaultdict(collections.Counter)
    for ins in corpus["inscriptions"]:
        for tok in ins["clean_tokens"]:
            p = parser.parse(tok)
            stem_freq[p.root] += 1
            for s in p.suffixes:
                stem_sufs[p.root][s] += 1
            for pr in p.prefixes:
                stem_prefs[p.root][pr] += 1
            # Also track raw token match
            if tok != p.root:
                stem_freq[tok] += 1

    rng = np.random.default_rng(SEED)
    dossiers = []
    pan_p_indices = []
    pan_p_vals = []

    for item in lex_v3["quarantined_scholarly_trial"]:
        hw = item["canonical"]
        freq = int(stem_freq.get(hw, 0))
        proposed_kind = item["kind"]
        proposed_field = map_kind_to_field(proposed_kind)
        gloss = item["proposed_gloss"]

        # Channel 1: Affix / POS paradigm check
        sufs = stem_sufs.get(hw, collections.Counter())
        prefs = stem_prefs.get(hw, collections.Counter())
        tot_s = max(1, sum(sufs.values()))
        v_share = (sum(c for s, c in sufs.items() if s in VERBAL_SUFS) + sum(prefs.values())) / (tot_s + sum(prefs.values()))
        n_share = sum(c for s, c in sufs.items() if s in NOMINAL_SUFS) / tot_s
        l_share = sum(c for s, c in sufs.items() if s in LOCATIVE_SUFS) / tot_s

        morph_status = "insufficient_data"
        if freq >= 3:
            if proposed_field == "verb":
                morph_status = "corroborated" if v_share >= 0.25 else ("mismatch" if n_share >= 0.65 and v_share == 0 else "ambiguous")
            elif proposed_field == "place":
                morph_status = "corroborated" if (l_share >= 0.20 or n_share >= 0.25) else "ambiguous"
            elif proposed_field in ("title", "noun_adj", "kinship", "deity"):
                morph_status = "corroborated" if (n_share >= 0.20 or v_share < 0.50) else "mismatch"

        # Channel 2: Clean PPMI-SVD semantic field rank (Top-2 of 6)
        ppmi_status = "not_in_vocab"
        ppmi_rank = None
        ppmi_top = None
        if hw in v2i:
            vi = v2i[hw]
            ranked = sorted([(c, float(np.dot(emb[vi], cent))) for c, cent in centroids.items()], key=lambda x: x[1], reverse=True)
            ppmi_top = f"{ranked[0][0]} ({ranked[0][1]:.2f})"
            if proposed_field in centroids:
                ppmi_rank = [c for c, _ in ranked].index(proposed_field) + 1
                ppmi_status = "corroborated" if ppmi_rank <= 2 else ("mismatch" if ppmi_rank >= 5 else "ambiguous")

        # Channel 3: Cross-lingual corroboration (EXP16 EM Pan-Nubian concept match OR EXP03 Egyptian BH-FDR)
        gloss_words = set(re.findall(r"[a-z]{3,}", gloss.lower())) - {"the", "and", "for", "with", "from", "one", "word", "title", "verb", "noun", "maybe", "perhaps", "probably", "possibly"}
        matched_pan = [
            c for c in pan_concepts
            if set(re.findall(r"[a-z]{3,}", c["gloss"].lower())) & gloss_words
        ]
        pan_sim = None
        pan_p = None
        pan_best_gloss = None
        if matched_pan and len(to_phoneme_seq(hw)) >= 3:
            scored_m = []
            for c in matched_pan:
                bs = [float(np.mean([position_weighted_nes_similarity(hw, w, em_bonuses) for w in ws])) for ws in c["branch_forms"].values()]
                scored_m.append((c["gloss"], float(np.mean(bs))))
            pan_best_gloss, pan_sim = max(scored_m, key=lambda x: x[1])
            # Null distribution across all Pan-Nubian concepts
            all_sims = [
                float(np.mean([float(np.mean([position_weighted_nes_similarity(hw, w, em_bonuses) for w in ws])) for ws in c["branch_forms"].values()]))
                for c in pan_concepts
            ]
            pan_p = perm_pvalue(pan_sim, all_sims, alternative="greater")
            pan_p_indices.append(len(dossiers))
            pan_p_vals.append(pan_p)

        egy_hit = egy_pass.get(hw)
        cross_lingual_corrob = bool((pan_p is not None and pan_p < 0.05) or egy_hit is not None)

        # Synthesize strict multi-channel adjudication verdict
        corrob_count = (1 if morph_status == "corroborated" else 0) + (1 if ppmi_status == "corroborated" else 0) + (1 if cross_lingual_corrob else 0)
        mismatch_count = (1 if morph_status == "mismatch" else 0) + (1 if ppmi_status == "mismatch" else 0)

        if freq < 3:
            verdict = "INSUFFICIENT_CORPUS_ATTESTATION"
        elif corrob_count >= 2 and mismatch_count == 0:
            verdict = "CORROBORATED_MULTI_SIGNAL"
        elif mismatch_count >= 2 or (morph_status == "mismatch" and corrob_count == 0):
            verdict = "CONFLICT_MISMATCH"
        elif morph_status == "corroborated" or ppmi_status == "corroborated":
            verdict = "SINGLE_CHANNEL_SUPPORTED_OPEN"
        else:
            verdict = "UNRESOLVED_AMBIGUOUS"

        dossiers.append({
            "headword": hw,
            "raw_headword": item["raw_headword"],
            "scholarly_status": item["status"],
            "proposed_kind": proposed_kind,
            "proposed_gloss": gloss,
            "corpus_freq": freq,
            "channel1_morph": morph_status,
            "channel2_ppmi_svd": ppmi_status,
            "ppmi_proposed_rank": ppmi_rank,
            "ppmi_top_field": ppmi_top,
            "channel3_pan_nubian_sim": round(pan_sim, 4) if pan_sim is not None else None,
            "channel3_pan_nubian_p": round(pan_p, 6) if pan_p is not None else None,
            "channel3_pan_nubian_gloss": pan_best_gloss,
            "channel3_egyptian_fdr": egy_hit["egyptian_form"] if egy_hit else None,
            "adjudication_verdict": verdict,
        })

    if pan_p_vals:
        for idx, q in zip(pan_p_indices, bh_fdr(pan_p_vals)):
            dossiers[idx]["channel3_pan_nubian_bh_q"] = round(q, 6)

    verdict_counts = dict(collections.Counter(d["adjudication_verdict"] for d in dossiers))
    corroborated = [d for d in dossiers if d["adjudication_verdict"] == "CORROBORATED_MULTI_SIGNAL"]
    mismatches = [d for d in dossiers if d["adjudication_verdict"] == "CONFLICT_MISMATCH"]

    metrics = {
        "experiment": "exp19_scholarly_conflict_trial",
        "seed": SEED,
        "n_contested_entries_audited": len(dossiers),
        "verdict_distribution": verdict_counts,
        "corroborated_multi_signal": corroborated,
        "conflict_mismatches": mismatches,
        "all_dossiers": dossiers,
    }
    (PROCESSED_DIR / "exp19_conflict_trial.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# EXP19 — Blind Statistical Trial of Contested & Proposed Meroitic Meanings (Rilly 2003)",
        "",
        f"- **Total quarantined scholarly entries audited (`stated by one` / `disputed` / `proposed`):** {len(dossiers)}",
        f"- **Verdict distribution:** `{json.dumps(verdict_counts)}`",
        "",
        "## Corroborated Multi-Signal Entries (≥ 2 Independent Channels, Zero Contradictions)",
        "| Headword | Scholarly Status | Proposed Gloss | Freq | Morph | PPMI-SVD Rank | Cross-Lingual |",
        "|---|---|---|---:|---|---|---|",
    ]
    for d in corroborated:
        cl = d["channel3_egyptian_fdr"] or (f"PNub p={d['channel3_pan_nubian_p']:.3f}" if d["channel3_pan_nubian_p"] is not None else "—")
        lines.append(f"| `{d['headword']}` | {d['scholarly_status']} | {d['proposed_gloss'][:45]} | {d['corpus_freq']} | {d['channel1_morph']} | {d['ppmi_proposed_rank']} ({d['ppmi_top_field']}) | {cl} |")
    (EXP_DIR / "notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("EXP19 Verdict Distribution:", verdict_counts)
    print("EXP19 Corroborated Multi-Signal:", len(corroborated))
    for d in corroborated[:12]:
        print(f"  CORROB: {d['headword']:12s} ({d['scholarly_status']:13s}, n={d['corpus_freq']:3d}) -> '{d['proposed_gloss'][:35]:35s}' | morph={d['channel1_morph']} ppmi_rk={d['ppmi_proposed_rank']} pan_p={d['channel3_pan_nubian_p']} egy={d['channel3_egyptian_fdr']}")
    print("EXP19 Mismatches:", [(d["headword"], d["proposed_kind"], d["channel1_morph"], d["ppmi_top_field"]) for d in mismatches[:8]])


if __name__ == "__main__":
    main()
