"""EXP09: 11-Branch Pan-NES Multi-Branch Cognate Triangulation vs. 3-Language Control Family.

Moves beyond single-language medieval Old Nubian (`onw`) to test simultaneous consensus
across ALL 11 open Northern East Sudanic witnesses (3,754 forms):
  - CND (Apache 2.0): Proto-Nubian (pnu), Old Nubian (onw), Nobiin (fia), Dongolawi (dgl),
    Kenzi (xnz), Midob (mei), Birgid (brk), Proto-Kordofan Nubian (pkn)
  - ASJP (CC BY 4.0): Nara (nrb), Taman (tam/mgb), Nyimang/Afitti (nyi/aft)

Compares multi-branch consensus retrieval (LOO Concept ROC-AUC, MRR, Top-3 Recall,
and cross-branch consensus depth) against an unrelated 3-language negative control
family (Basque + Finnish + Swahili) using the EXP08 transducer + 1,000 permutations + BH-FDR.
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

from src.nes_transducer import transduced_similarity
from src.stats_utils import bh_fdr, perm_pvalue, roc_auc_score, to_phoneme_seq

SEED = 20261215
RAW_DIR = ROOT / "data" / "raw"
CND_DIR = RAW_DIR / "cnd"
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent

from experiments.exp08_proto_nes_sound_law_transducer.run import CORE_24_TRICONTROL


def load_all_11_nes_branches() -> Dict[str, List[Dict[str, str]]]:
    lemmas = {r["ID"]: (r.get("Lemma") or "").lower().strip() for r in csv.DictReader((CND_DIR / "LemmaTable.csv").open(encoding="utf-8"))}
    branches: Dict[str, List[Dict[str, str]]] = collections.defaultdict(list)
    for r in csv.DictReader((CND_DIR / "WordTable.csv").open(encoding="utf-8")):
        lid = r.get("Languoid_ID", "").strip()
        if lid not in ("pnu", "onw", "fia", "dgl", "xnz", "mei", "brk", "pkn"):
            continue
        form = (r.get("Form") or "").strip()
        if not form or len(to_phoneme_seq(form)) < 2:
            continue
        gloss = (r.get("Meaning") or "").strip()
        if not gloss or gloss.lower() == "comment":
            gloss = lemmas.get(r.get("Lemma_ID", ""), "")
        branches[f"cnd_{lid}"].append({
            "form": re.sub(r"[\*\-\(\)\[\]\?\.]", "", form).strip(),
            "gloss": (gloss + " " + lemmas.get(r.get("Lemma_ID", ""), "")).lower(),
        })

    asjp = json.loads((RAW_DIR / "asjp_nes_forms.json").read_text(encoding="utf-8"))
    for f in asjp["forms"]:
        br = f["branch"]
        if br not in ("Nara", "Taman", "Nyimang"):
            continue
        raw = f["form"].replace("7", "a").replace("E", "e").replace("3", "e").replace("S", "s").replace("C", "c").replace("N", "n").replace("5", "n").replace("L", "l").replace("T", "t").replace("8", "t").replace("~", "").replace("$", "")
        if len(to_phoneme_seq(raw)) >= 2:
            branches[f"asjp_{br.lower()}"].append({
                "form": raw,
                "gloss": f["concept"].lower().strip(),
            })
    return dict(branches)


def branch_concept_forms(entries: List[Dict[str, str]], keys: List[str]) -> List[str]:
    hits = []
    for e in entries:
        toks = set(re.findall(r"[a-z]+", e["gloss"]))
        if any((k in toks) or (len(k) >= 4 and k in e["gloss"]) for k in keys):
            hits.append(e["form"])
    return list(dict.fromkeys(hits))


def main() -> None:
    branches = load_all_11_nes_branches()
    n = len(CORE_24_TRICONTROL)

    # Build 24 x 24 multi-branch consensus matrix:
    # For each (meroitic_i, concept_j), compute the mean similarity across all NES branches
    # that attest concept_j (weighting each branch equally, so no single large branch dominates!).
    nes_mat = np.zeros((n, n), dtype=float)
    ctrl_mat = np.zeros((n, n), dtype=float)
    branch_individual: Dict[str, np.ndarray] = {b: np.full((n, n), np.nan) for b in branches}
    dossiers: List[Dict[str, Any]] = []

    for i, row_i in enumerate(CORE_24_TRICONTROL):
        m_i = row_i["meroitic"]
        for j, row_j in enumerate(CORE_24_TRICONTROL):
            b_scores = []
            for bname, bentries in branches.items():
                keys = row_j["asjp_keys"] if bname.startswith("asjp_") else row_j["cnd_keys"]
                forms = branch_concept_forms(bentries, keys)
                if forms:
                    sc = float(np.mean([transduced_similarity(m_i, w, mode="full_sound_laws") for w in forms]))
                    b_scores.append(sc)
                    branch_individual[bname][i, j] = sc
            nes_mat[i, j] = float(np.mean(b_scores)) if b_scores else 0.0

            # Unrelated 3-language control family (Basque + Finnish + Swahili) under IDENTICAL sound-law transducer!
            c_scores = [
                transduced_similarity(m_i, row_j["basque"], mode="full_sound_laws"),
                transduced_similarity(m_i, row_j["finnish"], mode="full_sound_laws"),
                transduced_similarity(m_i, row_j["swahili"], mode="full_sound_laws"),
            ]
            ctrl_mat[i, j] = float(np.mean(c_scores))

        # Build concept-level dossier for true concept i
        b_detail = {}
        for bname, bentries in branches.items():
            keys = row_i["asjp_keys"] if bname.startswith("asjp_") else row_i["cnd_keys"]
            forms = branch_concept_forms(bentries, keys)
            if forms:
                scored = sorted([(w, transduced_similarity(m_i, w, mode="full_sound_laws")) for w in forms], key=lambda x: x[1], reverse=True)
                b_detail[bname] = {"best_form": scored[0][0], "sim": round(scored[0][1], 3), "mean_sim": round(float(np.mean([s for _, s in scored])), 3)}
        # Rank of true concept i across all 24 concepts in 11-branch Pan-NES consensus
        row_order = list(np.argsort(-nes_mat[i]))
        true_rank = row_order.index(i) + 1
        n_supporting_branches = sum(1 for v in b_detail.values() if v["sim"] >= 0.45)
        dossiers.append({
            "meroitic": m_i,
            "concept": row_i["concept"],
            "pan_nes_consensus_sim": round(float(nes_mat[i, i]), 4),
            "control_3lang_sim": round(float(ctrl_mat[i, i]), 4),
            "pan_nes_rank_out_of_24": true_rank,
            "n_attesting_branches": len(b_detail),
            "n_strong_branches_ge045": n_supporting_branches,
            "top_branch_witnesses": dict(sorted(b_detail.items(), key=lambda x: x[1]["sim"], reverse=True)[:5]),
        })

    rng = np.random.default_rng(SEED)

    def _eval_matrix(mat: np.ndarray, label: str, n_perm: int = 1000) -> Dict[str, Any]:
        obs = float(np.mean(np.diag(mat)))
        nulls = [float(np.mean(mat[np.arange(n), rng.permutation(n)])) for _ in range(n_perm)]
        mu, sd = float(np.mean(nulls)), float(np.std(nulls)) or 1e-9
        p = perm_pvalue(obs, nulls, alternative="greater")
        y_true = [1 if i == j else 0 for i in range(n) for j in range(n)]
        y_score = [float(mat[i, j]) for i in range(n) for j in range(n)]
        auc = roc_auc_score(y_true, y_score)
        ranks = [list(np.argsort(-mat[i])).index(i) + 1 for i in range(n)]
        return {
            "family": label,
            "n_concepts": n,
            "obs_mean": round(obs, 4),
            "null_mean": round(mu, 4),
            "delta": round(obs - mu, 4),
            "z_score": round((obs - mu) / sd, 3),
            "concept_roc_auc": round(auc, 4),
            "mrr": round(float(np.mean([1.0 / r for r in ranks])), 4),
            "top3_recall": round(sum(1 for r in ranks if r <= 3) / n, 4),
            "perm_p": round(p, 6),
        }

    pan_nes_summary = _eval_matrix(nes_mat, "Pan-NES 11-Branch Consensus")
    ctrl_3lang_summary = _eval_matrix(ctrl_mat, "Control 3-Language Family (Basque+Finnish+Swahili)")

    # Per-branch breakdown (all 11 individual NES branches!)
    per_branch = {}
    b_ps = []
    b_names = sorted(branches.keys())
    for bn in b_names:
        bm = branch_individual[bn]
        valid_idx = [i for i in range(n) if not np.isnan(bm[i, i])]
        if len(valid_idx) < 5:
            per_branch[bn] = {"n_concepts": len(valid_idx), "status": "too_few"}
            b_ps.append(1.0)
            continue
        sub = bm[np.ix_(valid_idx, valid_idx)]
        sub = np.nan_to_num(sub, nan=float(np.nanmean(sub)))
        m = len(valid_idx)
        obs = float(np.mean(np.diag(sub)))
        nulls = [float(np.mean(sub[np.arange(m), rng.permutation(m)])) for _ in range(1000)]
        mu, sd = float(np.mean(nulls)), float(np.std(nulls)) or 1e-9
        p = perm_pvalue(obs, nulls, alternative="greater")
        b_ps.append(p)
        per_branch[bn] = {
            "n_forms": len(branches[bn]),
            "n_concepts": m,
            "obs_mean": round(obs, 4),
            "null_mean": round(mu, 4),
            "delta": round(obs - mu, 4),
            "z_score": round((obs - mu) / sd, 3),
            "perm_p": round(p, 6),
        }

    # BH-FDR across primary comparison + 11 branches
    q_primary = bh_fdr([pan_nes_summary["perm_p"], ctrl_3lang_summary["perm_p"]])
    pan_nes_summary["bh_q"] = round(q_primary[0], 6)
    ctrl_3lang_summary["bh_q"] = round(q_primary[1], 6)

    q_branches = bh_fdr(b_ps)
    for bn, q in zip(b_names, q_branches):
        if "perm_p" in per_branch[bn]:
            per_branch[bn]["bh_q"] = round(q, 6)
            per_branch[bn]["passes_bh_fdr_005"] = bool(q < 0.05)

    dossiers.sort(key=lambda x: (x["pan_nes_rank_out_of_24"], -x["pan_nes_consensus_sim"]))

    metrics = {
        "experiment": "exp09_pan_nes_multibranch_triangulation",
        "seed": SEED,
        "total_nes_forms": sum(len(v) for v in branches.values()),
        "n_nes_branches": len(branches),
        "pan_nes_consensus": pan_nes_summary,
        "control_3lang_consensus": ctrl_3lang_summary,
        "per_branch_breakdown": per_branch,
        "concept_dossiers": dossiers,
    }
    (PROCESSED_DIR / "exp09_pan_nes_triangulation.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    notes = f"""# EXP09 — 11-Branch Pan-NES Multi-Branch Triangulation

- **11-Branch Pan-NES Consensus (`3,754` forms across 8 Nubian + Nara + Taman + Nyimang):**
  - `z = {pan_nes_summary['z_score']:+.2f}`, `ROC-AUC = {pan_nes_summary['concept_roc_auc']:.4f}`, `Top-3 Recall = {100*pan_nes_summary['top3_recall']:.1f}%`, `perm p = {pan_nes_summary['perm_p']:.4f}`, **`BH q = {pan_nes_summary['bh_q']:.4f}`**
- **Unrelated 3-Language Control Family (Basque + Finnish + Swahili, identical transducer):**
  - `z = {ctrl_3lang_summary['z_score']:+.2f}`, `ROC-AUC = {ctrl_3lang_summary['concept_roc_auc']:.4f}`, `Top-3 Recall = {100*ctrl_3lang_summary['top3_recall']:.1f}%`, `perm p = {ctrl_3lang_summary['perm_p']:.4f}`, **`BH q = {ctrl_3lang_summary['bh_q']:.4f}`**
"""
    (EXP_DIR / "notes.md").write_text(notes, encoding="utf-8")
    print("EXP09 Pan-NES 11-branch:", pan_nes_summary)
    print("EXP09 Control 3-lang:   ", ctrl_3lang_summary)
    print("EXP09 Per-branch:")
    for bn, d in per_branch.items():
        if "z_score" in d:
            print(f"  {bn:14s} n={d['n_concepts']:2d} z={d['z_score']:+.2f} delta={d['delta']:+.4f} p={d['perm_p']:.4f} q={d['bh_q']:.4f} pass={d['passes_bh_fdr_005']}")


if __name__ == "__main__":
    main()
