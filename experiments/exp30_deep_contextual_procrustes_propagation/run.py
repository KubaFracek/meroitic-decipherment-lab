"""EXP30: Deep Contextual Procrustes v5 Semantic Propagation & 3-Way Convergence Matrix
(EXP28 Napatan Motif × EXP29 Bayesian EM Non-ps × EXP30 Clean Procrustes v5 -> Egyptian AES).

Retrains zero-augmentation, lacuna-safe (`□`-respecting) PPMI-SVD embeddings on the
scaled `corpus_v5_scaled.json` (428 unique inscriptions, 8,110 clean tokens), verifies
Leave-One-Out Orthogonal Procrustes alignment (`Meroitic v5 -> Middle/Late Egyptian AES`)
against Basque and Finnish negative controls (1,000 permutations + BH-FDR), and projects
the top recurring unknown royal stems from `REM 1003` (`qebe`, `seb`, `wte`, `yitnide`,
`trodeb`, `wse`, `eqe`) and `REM 1044` (`kek`, `ihlhto`, `aleqese`) into Egyptian AES
semantic space, cross-checking convergence with EXP28 and EXP29.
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
from experiments.exp13_ppmi_svd_semantic_propagation.run import build_clean_ppmi_svd
from experiments.exp24_clean_procrustes_alignment_audit.run import (
    build_text_ppmi_svd,
    eval_loo_procrustes,
    load_egyptian_aes_sentences,
    load_ud_sentences,
)

SEED = 20261215
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent

# Standard Middle/Late Egyptian AES core glosses (for transparent interpretation of projected AES neighbors)
AES_CORE_GLOSSES: Dict[str, str] = {
    "nsw": "king", "nṯr": "god", "nṯrw": "gods", "jmn": "Amun", "ꜣst": "Isis", "wsjr": "Osiris",
    "z": "man", "zꜣ": "son", "zꜣt": "daughter", "ḥmt": "woman/wife", "mwt": "mother", "jt": "father",
    "sn": "brother", "snt": "sister", "t": "bread", "ḥnqt": "beer", "mw": "water", "nfr": "good/beautiful",
    "wr": "great/chief", "ꜥꜣ": "great/large", "ḥmnṯr": "priest", "zš": "scribe/write", "tꜣ": "land/earth",
    "rdj": "give/place", "dj": "give", "ꜥnḫ": "life/live", "ꜥšꜣ": "many/abundant", "msj": "give birth",
    "pr": "house/temple", "prj": "go forth", "nb": "lord/every", "rn": "name", "ḥm": "majesty/servant",
    "mꜣꜥ": "true/just", "jrj": "make/do", "ḏd": "say/speak", "m": "in/as", "n": "to/for/of", "r": "toward/to",
    "ḥr": "upon/Horus", "ḫr": "with/fall", "ḫft": "before/enemy", "jw": "is/come", "wnn": "exist/be",
    "sḏm": "hear", "mꜣꜣ": "see", "rḫ": "know", "mrj": "love/beloved", "ḫꜥj": "appear/crown",
    "smꜣ": "slay/unite", "jṯj": "seize/take", "jn": "by/bring", "jnj": "bring/fetch", "šmj": "go/walk",
    "hꜣb": "send", "spr": "reach/arrive", "ḫsf": "repel", "sḫr": "overthrow/plan", "ḥwj": "strike/smite",
    "kꜣ": "ka/spirit/bull", "bꜣ": "ba/soul", "jb": "heart", "ꜥ": "arm/hand", "rd": "foot", "tp": "head",
    "pt": "sky/heaven", "rꜥ": "sun/Ra", "hrw": "day", "rnpt": "year", "nḥḥ": "eternity", "ḏt": "forever",
    "ḥtp": "offering/peace", "qrs": "burial", "jmꜣḫ": "revered", "sꜥḥ": "noble", "sr": "official",
    "mšꜥ": "army/expedition", "njwt": "city/town", "dmi": "town/harbor", "jtrw": "river/Nile",
    "ḫꜣst": "foreign land/desert", "nbw": "gold", "ḥḏ": "silver/white", "jḥ": "cattle", "mnmn": "herds",
    "sqrw": "captives", "ḫfty": "enemy", "wḏ": "decree/command", "wḏꜣ": "prosperous/proceed",
    "snb": "health", "wꜣs": "dominion", "ḫpr": "become", "mn": "endure/remain", "ꜥq": "enter",
    "dwꜣ": "praise/adore", "snsn": "breathe/fraternize", "swr": "drink", "wnm": "eat", "fꜣj": "carry/lift",
    "šsp": "receive/accept", "ꜥḥꜥ": "stand", "ḥmsj": "sit/dwell", "nḏ": "protect", "mkj": "protect",
    "sḫm": "power/mighty", "nḫt": "strong/victory", "qnt": "valor", "bꜣw": "might/fame",
    "kmt": "Egypt", "kš": "Kush", "p": "the (masc)", "tꜣy": "the (fem)", "pn": "this", "tn": "this (fem)",
    "f": "he/his", "s": "she/her", "sn": "they/brother", "k": "you", "j": "I/my",
    "ḥꜣt": "front/heart", "pḥ": "reach", "ꜥš": "call/summon", "st": "place/seat", "bw": "place",
    "wꜣt": "road/way", "ḏw": "mountain", "ꜣḫt": "horizon/field", "š": "lake/pool", "jmnw": "Amun",
    "swḏ": "hand over/bequeath", "jm": "therein/among", "ṯn": "you (pl)/this", "ẖrdpl": "children",
    "wꜣst": "Thebes", "jdnw": "deputy/viceroy", "rꜥms": "Ramesses", "wy": "how! (exclam.)",
    "wtḥrw": "embalmer/ritualist", "ḫꜥ": "appear/diadem", "šꜥ": "sand/begin", "sḥtp": "pacify/offer",
    "djt": "giving", "rḫt": "list/amount", "jr": "as for/if", "ḫnt": "south/foremost",
}


def load_kellia_aes_gloss_map() -> Dict[str, str]:
    """Supplement AES_CORE_GLOSSES with direct Egyptian transliteration -> gloss mappings from KELLIA."""
    gmap = dict(AES_CORE_GLOSSES)
    p = RAW_DIR / "kellia_egyptian_etymologies.tab"
    if p.exists():
        with p.open(encoding="utf-8") as f:
            _ = f.readline()
            for ln in f:
                parts = ln.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                eg = re.sub(r"[^a-zA-Zꜣꜥḥḫẖšṯḏỉ]", "", parts[1].strip()).lower()
                gloss = parts[4].strip().split(";")[0].split(",")[0][:36]
                if eg and gloss and eg not in gmap:
                    gmap[eg] = gloss
    return gmap


def main() -> None:
    corpus_v5 = json.loads((PROCESSED_DIR / "corpus_v5_scaled.json").read_text(encoding="utf-8"))
    lex_base = json.loads((PROCESSED_DIR / "meroitic_known_lexicon.json").read_text(encoding="utf-8"))
    morph_model = json.loads((PROCESSED_DIR / "exp01_morphology_model.json").read_text(encoding="utf-8"))
    exp28 = json.loads((PROCESSED_DIR / "exp28_napatan_alignment.json").read_text(encoding="utf-8"))
    exp29 = json.loads((PROCESSED_DIR / "exp29_bayesian_em_results.json").read_text(encoding="utf-8"))

    confirmed_lex = {e["canonical"]: e for e in lex_base["lexical_entries"]}
    for e in lex_base["lexical_entries"]:
        for v in e.get("variants", []):
            confirmed_lex.setdefault(v, e)
    parser = MeroiticMorphV2(confirmed_lex, morph_model["all_suffix_scores"], include_consensus_variants=True)

    # 1. Build clean zero-augmentation, gap-safe PPMI-SVD on corpus_v5_scaled.json (428 texts, 8,110 tokens)
    m_vocab, m_emb, _ = build_clean_ppmi_svd(corpus_v5["inscriptions"], parser, min_freq=2, window=2, dim=16)
    m_v2i = {w: i for i, w in enumerate(m_vocab)}

    eg_sents = load_egyptian_aes_sentences()
    eg_vocab, eg_emb = build_text_ppmi_svd(eg_sents, min_freq=2, window=3, dim=16)
    eg_v2i = {w: i for i, w in enumerate(eg_vocab)}
    eg_gloss_map = load_kellia_aes_gloss_map()

    eu_vocab, eu_emb = build_text_ppmi_svd(load_ud_sentences(RAW_DIR / "eu_bdt-ud-train.conllu", 800), min_freq=2, window=3, dim=16)
    eu_v2i = {w: i for i, w in enumerate(eu_vocab)}
    fi_vocab, fi_emb = build_text_ppmi_svd(load_ud_sentences(RAW_DIR / "fi_tdt-ud-train.conllu", 800), min_freq=2, window=3, dim=16)
    fi_v2i = {w: i for i, w in enumerate(fi_vocab)}

    mero_egy_seeds = [
        ("qore", "nsw"), ("mk", "nṯr"), ("amni", "jmn"), ("wos", "ꜣst"), ("asori", "wsjr"),
        ("abr", "z"), ("kdi", "ḥmt"), ("ste", "mwt"), ("ar", "zꜣ"), ("kdise", "snt"),
        ("wide", "sn"), ("at", "t"), ("ato", "mw"), ("mlo", "nfr"), ("lh", "wr"),
        ("ant", "ḥmnṯr"), ("ssor", "zš"), ("to", "tꜣ"), ("l", "rdj"), ("pwrite", "ꜥnḫ"),
        ("mhe", "ꜥšꜣ"), ("ms", "msj"), ("npte", "pr"),
    ]
    mero_eu_seeds = [
        ("qore", "errege"), ("mk", "jainko"), ("abr", "gizon"), ("kdi", "emakume"),
        ("ste", "ama"), ("ar", "haur"), ("wide", "anai"), ("ato", "ur"),
        ("mlo", "on"), ("lh", "handi"), ("mhe", "asko"), ("to", "lur"),
        ("l", "eman"), ("ked", "hil"), ("dm", "hartu"), ("are", "eman"),
        ("k", "ekarri"), ("sxe", "txiki"), ("pwrite", "bizi"), ("at", "ogi"),
    ]
    mero_fi_seeds = [
        ("qore", "kuningas"), ("mk", "jumala"), ("abr", "mies"), ("kdi", "nainen"),
        ("ste", "äiti"), ("ar", "lapsi"), ("wide", "veli"), ("ato", "vesi"),
        ("mlo", "hyvä"), ("lh", "suuri"), ("mhe", "paljon"), ("to", "maa"),
        ("l", "antaa"), ("ked", "tappaa"), ("dm", "ottaa"), ("k", "tuoda"),
        ("sxe", "pieni"), ("pwrite", "elämä"), ("at", "leipä"), ("yireqe", "etelä"),
    ]

    rng = np.random.default_rng(SEED)
    res_eg = eval_loo_procrustes(mero_egy_seeds, m_v2i, m_emb, eg_v2i, eg_emb, rng, n_perm=1000)
    res_eu = eval_loo_procrustes(mero_eu_seeds, m_v2i, m_emb, eu_v2i, eu_emb, rng, n_perm=1000)
    res_fi = eval_loo_procrustes(mero_fi_seeds, m_v2i, m_emb, fi_v2i, fi_emb, rng, n_perm=1000)

    ps = [res_eg.get("perm_p", 1.0), res_eu.get("perm_p", 1.0), res_fi.get("perm_p", 1.0)]
    for r, q in zip((res_eg, res_eu, res_fi), bh_fdr(ps)):
        if "perm_p" in r:
            r["bh_q"] = round(q, 6)
            r["passes_bh_fdr_005"] = bool(q < 0.05)

    # 2. Fit full Procrustes rotation W on all shared bilingual anchor pairs
    d = min(m_emb.shape[1], eg_emb.shape[1], 12)
    shared = res_eg["shared_pairs"]
    X_anc = np.array([m_emb[m_v2i[m], :d] for m, _ in shared])
    Y_anc = np.array([eg_emb[eg_v2i[t], :d] for _, t in shared])
    X_anc /= (np.linalg.norm(X_anc, axis=1, keepdims=True) + 1e-9)
    Y_anc /= (np.linalg.norm(Y_anc, axis=1, keepdims=True) + 1e-9)
    U, _, Vt = np.linalg.svd(X_anc.T @ Y_anc)
    W_full = U @ Vt

    # Filter Egyptian AES projection targets to content words (len >= 2)
    eg_content_idx = [i for i, w in enumerate(eg_vocab) if len(w) >= 2 and w not in {"jw", "pn", "tn", "pf", "tf"}]
    eg_content_mat = eg_emb[eg_content_idx, :d]
    eg_content_mat = eg_content_mat / (np.linalg.norm(eg_content_mat, axis=1, keepdims=True) + 1e-9)

    # 3. Project focus unknown royal stems from REM 1003 & REM 1044
    focus_stems = ["qebe", "seb", "wte", "yitnide", "trodeb", "kek", "ihlhto", "aleqese", "wse", "eqe"]
    projections: Dict[str, Any] = {}
    convergence_matrix: List[Dict[str, Any]] = []

    exp28_zones = exp28.get("unknown_royal_stems_napatan_zones", {})
    exp29_focus = exp29.get("focus_royal_stems_em_pan_nes", {})

    for st in focus_stems:
        parsed_root = parser.parse(st).root
        lookup_key = st if st in m_v2i else (parsed_root if parsed_root in m_v2i else None)
        in_vocab = lookup_key is not None
        # Within-Meroitic top-5 nearest neighbors (v5 PPMI-SVD)
        mero_nn = []
        eg_nn = []
        if in_vocab:
            vi = m_v2i[lookup_key]
            msims = m_emb @ m_emb[vi]
            for idx in np.argsort(-msims):
                w = m_vocab[int(idx)]
                if w != lookup_key:
                    gl = confirmed_lex[w]["gloss"] if w in confirmed_lex else "?"
                    mero_nn.append({"stem": w, "cos": round(float(msims[int(idx)]), 4), "gloss": gl})
                    if len(mero_nn) >= 5:
                        break
            # Project into aligned Egyptian AES space via W_full
            v_d = m_emb[vi, :d]
            v_d = v_d / (np.linalg.norm(v_d) + 1e-9)
            proj = v_d @ W_full
            proj /= (np.linalg.norm(proj) + 1e-9)
            esims = eg_content_mat @ proj
            for rank_i in np.argsort(-esims)[:5]:
                ew = eg_vocab[eg_content_idx[int(rank_i)]]
                eg_nn.append({
                    "egyptian_aes": ew,
                    "cos": round(float(esims[int(rank_i)]), 4),
                    "gloss": eg_gloss_map.get(ew, "(AES unglossed)"),
                })

        z_info = exp28_zones.get(st, {})
        em_info = exp29_focus.get(st, {}) or exp29_focus.get(parsed_root, {})
        projections[st] = {
            "lemmatized_key": lookup_key or parsed_root,
            "in_v5_ppmi_vocab": in_vocab,
            "meroitic_v5_neighbors": mero_nn,
            "projected_egyptian_aes_neighbors": eg_nn,
        }

        # Honest 3-way convergence summary
        nap_summary = "; ".join(f"{rid}:{d['dominant_napatan_motif']}({d['n_occ']})" for rid, d in z_info.items()) or "none"
        em_summary = (
            f"{em_info['target_form']} '{em_info['target_gloss'][:28]}' (EM={em_info['em_score']:.2f}, q={em_info['item_bh_q']:.2f}, gate=FAIL)"
            if em_info else "n/a"
        )
        eg_summary = (
            ", ".join(f"{x['egyptian_aes']}({x['gloss']}:{x['cos']:.2f})" for x in eg_nn[:3])
            if eg_nn else "OOV (freq<2)"
        )
        mero_summary = (
            ", ".join(f"{x['stem']}({x['gloss'][:14]}:{x['cos']:.2f})" for x in mero_nn[:3])
            if mero_nn else "OOV (freq<2)"
        )
        convergence_matrix.append({
            "stem": st,
            "exp28_napatan_zone": nap_summary,
            "exp29_em_pan_nes": em_summary,
            "exp30_meroitic_v5_nn": mero_summary,
            "exp30_egyptian_aes_nn": eg_summary,
            "statistically_validated_meaning": False,  # Honest gate: zero unanchored stems pass all 3 BH-FDR gates
            "status": "HYPOTHESIS_ONLY_UNVALIDATED",
        })

    metrics = {
        "experiment": "exp30_deep_contextual_procrustes_propagation",
        "seed": SEED,
        "corpus_v5_vocab_size": len(m_vocab),
        "egyptian_aes_vocab_size": len(eg_vocab),
        "procrustes_v5_to_egyptian_aes": res_eg,
        "procrustes_v5_to_basque_control": res_eu,
        "procrustes_v5_to_finnish_control": res_fi,
        "focus_royal_stem_projections": projections,
        "three_way_convergence_matrix": convergence_matrix,
    }
    (PROCESSED_DIR / "exp30_procrustes_v5.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# EXP30 — Clean Procrustes v5 Alignment & 3-Way Convergence Matrix",
        "",
        "## LOO Orthogonal Procrustes Alignment on Scaled `corpus_v5_scaled.json` (428 texts, 8,110 tokens)",
        f"- **Meroitic v5 -> Egyptian AES**: `n={res_eg['n_shared_anchors']}`, LOO cosine = **{res_eg['loo_mean_cosine']:.4f}** (null `{res_eg['null_mean_cosine']:.4f}`), **ROC-AUC = {res_eg['loo_roc_auc']:.4f}**, Top-3 = **{res_eg['loo_top3_recall']*100:.1f}%**, MRR = `{res_eg['loo_mrr']:.4f}`, `p = {res_eg['perm_p']:.4f}`, **`BH q = {res_eg['bh_q']:.4f}`** (`passes={res_eg['passes_bh_fdr_005']}`)",
        f"- **Meroitic v5 -> Basque Control**: `n={res_eu['n_shared_anchors']}`, LOO cosine = `{res_eu['loo_mean_cosine']:.4f}`, ROC-AUC = `{res_eu['loo_roc_auc']:.4f}`, `p = {res_eu['perm_p']:.4f}`, `BH q = {res_eu['bh_q']:.4f}` (`passes={res_eu['passes_bh_fdr_005']}`)",
        f"- **Meroitic v5 -> Finnish Control**: `n={res_fi['n_shared_anchors']}`, LOO cosine = `{res_fi['loo_mean_cosine']:.4f}`, ROC-AUC = `{res_fi['loo_roc_auc']:.4f}`, `p = {res_fi['perm_p']:.4f}`, `BH q = {res_fi['bh_q']:.4f}` (`passes={res_fi['passes_bh_fdr_005']}`)",
        "",
        "## 3-Way Convergence Matrix (EXP28 Napatan × EXP29 EM Pan-NES × EXP30 Procrustes v5 AES)",
        "| Stem | EXP28 Napatan Zone | EXP29 EM Pan-NES (Gate=FAIL) | EXP30 Meroitic v5 NN | EXP30 Projected Egyptian AES NN |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in convergence_matrix:
        lines.append(f"| `{row['stem']}` | {row['exp28_napatan_zone']} | {row['exp29_em_pan_nes']} | {row['exp30_meroitic_v5_nn']} | {row['exp30_egyptian_aes_nn']} |")
    (EXP_DIR / "notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"EXP30 Procrustes v5 -> Egyptian AES : n={res_eg['n_shared_anchors']} AUC={res_eg['loo_roc_auc']:.4f} Top3={res_eg['loo_top3_recall']*100:.1f}% p={res_eg['perm_p']:.4f} q={res_eg['bh_q']:.4f} PASS={res_eg['passes_bh_fdr_005']}")
    print(f"EXP30 Procrustes v5 -> Basque Ctrl  : n={res_eu['n_shared_anchors']} AUC={res_eu['loo_roc_auc']:.4f} p={res_eu['perm_p']:.4f} q={res_eu['bh_q']:.4f}")
    print(f"EXP30 Procrustes v5 -> Finnish Ctrl : n={res_fi['n_shared_anchors']} AUC={res_fi['loo_roc_auc']:.4f} p={res_fi['perm_p']:.4f} q={res_fi['bh_q']:.4f}")
    print("EXP30 3-Way Convergence Summary:")
    for row in convergence_matrix:
        print(f"  {row['stem']:9s} | Nap:{row['exp28_napatan_zone']:32s} | MeroNN:{row['exp30_meroitic_v5_nn'][:42]:42s} | AES:{row['exp30_egyptian_aes_nn'][:48]}")


if __name__ == "__main__":
    main()
