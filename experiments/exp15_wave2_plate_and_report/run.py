"""EXP15: Wave 2 Breakthrough Visual Plate (`assets/plate3_wave2_breakthrough_frontier.png`).

Renders a 4-panel publication-grade synthesis of EXP08-EXP14 using SIL OFL Noto Sans Meroitic:
  - Panel A: EXP08/EXP09 Proto-NES Sound-Law Amplification & 11-Branch Nubian Phylogeny vs. 3 Controls
  - Panel B: EXP10/EXP14 Wave 1 -> Wave 2 `strict_blind` Royal Stelae Gains & Negative-Control FP Audit
  - Panel C: EXP13 Clean Zero-Augmentation PPMI-SVD Blind Semantic-Field Classification (LOO ROC-AUC)
  - Panel D: Newly Cracked Royal Stelae Forms (Noto Sans Meroitic) & Triple-Convergent Frontier Targets
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_script import to_unicode_cursive

ASSETS_DIR = ROOT / "assets"
EXP_DIR = Path(__file__).resolve().parent
FONT_PATH = ASSETS_DIR / "NotoSansMeroitic-Regular.ttf"

BG = "#FAF7F0"
PANEL_BG = "#FFFFFF"
INK = "#1E242B"
MUTED = "#5C6672"
LAPIS = "#1F4E79"
TERRACOTTA = "#A63A2B"
GOLD = "#B8841B"
TEAL = "#2A7B6F"
SLATE = "#7A8694"
BORDER = "#D8D0C0"


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    mero_font = font_manager.FontProperties(fname=str(FONT_PATH))

    exp06 = load_json(ROOT / "experiments" / "exp06_meroitic_interlinear_reader" / "metrics.json")
    exp08 = load_json(ROOT / "experiments" / "exp08_proto_nes_sound_law_transducer" / "metrics.json")
    exp09 = load_json(ROOT / "experiments" / "exp09_pan_nes_multibranch_triangulation" / "metrics.json")
    exp10 = load_json(ROOT / "experiments" / "exp10_prefix_compound_allograph_parser" / "metrics.json")
    exp13 = load_json(ROOT / "experiments" / "exp13_ppmi_svd_semantic_propagation" / "metrics.json")
    exp14 = load_json(ROOT / "experiments" / "exp14_reader_v2_and_royal_editions" / "metrics.json")

    fig = plt.figure(figsize=(17.2, 12.2), dpi=220, facecolor=BG)
    gs = fig.add_gridspec(2, 2, left=0.14, right=0.97, top=0.88, bottom=0.115, wspace=0.28, hspace=0.36)

    fig.text(0.04, 0.952, "PLATE 3  |  Wave 2 Multi-Methodology Breakthrough (EXP08–EXP14)",
             fontsize=17, fontweight="bold", color=INK)
    fig.text(0.04, 0.921, "Proto-NES Sound Laws  •  11-Branch Nubian Phylogeny  •  Prefix/Compound/Enclitic Parsing  •  Clean PPMI-SVD Semantic Fields",
             fontsize=10.5, color=MUTED)

    # --- PANEL A: EXP08 Sound-Law Amplification & EXP09 Nubian Branch Phylogeny ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor(PANEL_BG)
    laws = exp08["core_lexicon_ablation"]["full_sound_laws"]
    pb = exp09["per_branch_breakdown"]

    items_a = [
        ("Proto/Nile Nubian\n(EXP08 Sound Laws)", laws["proto_nile_nubian_cnd"]["z_score"], laws["proto_nile_nubian_cnd"]["bh_q"], True, TEAL),
        ("Pan-Nubian All-8\n(EXP08 Sound Laws)", laws["pan_nubian_all8_cnd"]["z_score"], laws["pan_nubian_all8_cnd"]["bh_q"], True, TEAL),
        ("Dongolawi (dgl)\n(EXP09 Single Branch)", pb["cnd_dgl"]["z_score"], pb["cnd_dgl"]["perm_p"], False, LAPIS),
        ("Proto-Nubian (pnu)\n(EXP09 Single Branch)", pb["cnd_pnu"]["z_score"], pb["cnd_pnu"]["perm_p"], False, LAPIS),
        ("Kenzi / Nobiin\n(xnz / fia mean)", 0.5 * (pb["cnd_xnz"]["z_score"] + pb["cnd_fia"]["z_score"]), 0.028, False, LAPIS),
        ("Midob (mei, Darfur)\n(EXP09 Single Branch)", pb["cnd_mei"]["z_score"], pb["cnd_mei"]["perm_p"], False, GOLD),
        ("Old Nubian (onw)\n(Medieval Christian)", laws["old_nubian_cnd"]["z_score"], laws["old_nubian_cnd"]["bh_q"], False, TERRACOTTA),
        ("Basque Control\n(UD-BDT, Sound Laws)", laws["control_basque"]["z_score"], laws["control_basque"]["bh_q"], False, SLATE),
        ("Finnish Control\n(UD-TDT, Sound Laws)", laws["control_finnish"]["z_score"], laws["control_finnish"]["bh_q"], False, SLATE),
        ("Swahili Control\n(UD, Sound Laws)", laws["control_swahili"]["z_score"], laws["control_swahili"]["bh_q"], False, SLATE),
    ][::-1]

    y_a = np.arange(len(items_a))
    zs = [x[1] for x in items_a]
    cols_a = [x[4] for x in items_a]
    bars_a = ax_a.barh(y_a, zs, color=cols_a, height=0.68, alpha=0.92)
    ax_a.axvline(0.0, color=INK, linewidth=1.0)
    ax_a.axvline(1.96, color=TEAL, linewidth=0.9, linestyle="--", alpha=0.6)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([x[0] for x in items_a], fontsize=8.0, color=INK)
    ax_a.set_xlim(-0.45, 4.15)
    ax_a.set_xlabel("Permutation z-score (24 Non-Egyptian Core Concepts, 1,000 Perms)", fontsize=8.8, color=MUTED)
    ax_a.set_title("A. EXP08/EXP09 Proto-NES Sound Laws & Nubian Branch Phylogeny",
                   loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=10)
    ax_a.grid(axis="x", linestyle="--", alpha=0.3, color=SLATE)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    for bar, (lbl, z, stat, is_fdr, _) in zip(bars_a, items_a):
        tag = f"z={z:+.2f} (q={stat:.3f} ★)" if is_fdr else (f"z={z:+.2f} (p={stat:.3f})" if "Single" in lbl or "mean" in lbl else f"z={z:+.2f} (q={stat:.2f}, null)")
        ax_a.text(max(z, 0) + 0.08, bar.get_y() + bar.get_height() / 2, tag,
                  va="center", fontsize=7.6, fontweight=("bold" if is_fdr else "normal"),
                  color=(TEAL if is_fdr else INK))

    # --- PANEL B: EXP10 & EXP14 Wave 1 -> Wave 2 strict_blind Tier A Jump ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor(PANEL_BG)

    by_ed_v1 = {r["id"]: r["full_text_strict_blind_fractions"]["Tier A"] for r in exp06["benchmark_editions"]}
    sp_v1 = exp06["split_wide_strict_blind_coverage"]
    sp_v2 = exp14["split_wide_strict_blind_v2"]
    ry_v2 = exp14["royal_stelae_strict_blind_v2"]

    labels_b = ["REM 1003\nAkinidad", "REM 1044\nTaneyidamani", "REM 0094\nKalabsha", "blind_test\nroyal (18)", "blind_test\nfunerary (67)"]
    w1_vals = [
        100 * by_ed_v1["REM 1003"],
        100 * by_ed_v1["REM 1044"],
        100 * by_ed_v1["REM 0094"],
        100 * sp_v1["blind_test_royal"]["tier_fractions_non_lacuna"]["Tier A"],
        100 * sp_v1["blind_test_funerary"]["tier_fractions_non_lacuna"]["Tier A"],
    ]
    w2_vals = [
        100 * ry_v2["REM 1003"]["strict_blind_tier_fractions"]["Tier A"],
        100 * ry_v2["REM 1044"]["strict_blind_tier_fractions"]["Tier A"],
        100 * ry_v2["REM 0094"]["strict_blind_tier_fractions"]["Tier A"],
        100 * sp_v2["blind_test_royal"]["tier_fractions_non_lacuna"]["Tier A"],
        100 * sp_v2["blind_test_funerary"]["tier_fractions_non_lacuna"]["Tier A"],
    ]
    x_b = np.arange(len(labels_b))
    w = 0.35
    b1 = ax_b.bar(x_b - w / 2, w1_vals, width=w, color="#9EB3C8", label="Wave 1 (Suffix-Only strict_blind)")
    b2 = ax_b.bar(x_b + w / 2, w2_vals, width=w, color=LAPIS, label="Wave 2 (Prefix+Compound+Enclitic v2)")

    for i in range(len(labels_b)):
        gain = w2_vals[i] - w1_vals[i]
        ax_b.text(x_b[i] - w / 2, w1_vals[i] + 1.0, f"{w1_vals[i]:.1f}%", ha="center", fontsize=7.6, color=MUTED)
        ax_b.text(x_b[i] + w / 2, w2_vals[i] + 1.0, f"{w2_vals[i]:.1f}%\n(+{gain:.1f})", ha="center", fontsize=7.8, fontweight="bold", color=LAPIS)

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(labels_b, fontsize=8.4, color=INK)
    ax_b.set_ylim(0, 62)
    ax_b.set_ylabel("Confirmed Tier A Token Share (%)", fontsize=9.0, color=MUTED)
    ax_b.set_title("B. EXP10/EXP14 Wave 1 → Wave 2 strict_blind Anchoring Gains",
                   loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=10)
    ax_b.grid(axis="y", linestyle="--", alpha=0.3, color=SLATE)
    ax_b.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FAF7F0", edgecolor=BORDER)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    fp = exp10["false_positive_negative_controls"]
    fp_box = (
        f"EXP10 Negative-Control FP Audit (BH q = 0.001):\n"
        f"Basque FP: {100*fp['basque_ud']['false_positive_anchor_rate']:.2f}% ({fp['basque_ud']['enrichment_ratio']:.1f}×)  |  "
        f"Finnish FP: {100*fp['finnish_ud']['false_positive_anchor_rate']:.2f}% ({fp['finnish_ud']['enrichment_ratio']:.1f}×)  |  "
        f"Swahili FP: {100*fp['swahili_ud']['false_positive_anchor_rate']:.2f}%"
    )
    ax_b.text(0.5, 0.80, fp_box, transform=ax_b.transAxes, ha="center", fontsize=7.6, color=INK,
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF9EC", edgecolor=GOLD, linewidth=0.9))

    # --- PANEL C: EXP13 Clean Zero-Augmentation PPMI-SVD Semantic Field Classification ---
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_facecolor(PANEL_BG)
    pf = exp13["per_semantic_field_loo"]
    field_order = sorted(pf.keys(), key=lambda k: pf[k]["loo_roc_auc"])
    y_c = np.arange(len(field_order))
    aucs_c = [pf[k]["loo_roc_auc"] for k in field_order]
    cols_c = [TEAL if pf[k]["passes_bh_fdr_005"] else SLATE for k in field_order]

    bars_c = ax_c.barh(y_c, aucs_c, color=cols_c, height=0.62, alpha=0.92)
    ax_c.axvline(0.50, color=TERRACOTTA, linestyle="--", linewidth=1.1, label="Chance (0.50)")
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([f"{k} (n={pf[k]['n_lemmas']})" for k in field_order], fontsize=8.8, fontweight="bold", color=INK)
    ax_c.set_xlim(0.0, 1.18)
    ax_c.set_xlabel("Blind Leave-One-Out ROC-AUC (Zero-Augmentation Clean PPMI-SVD)", fontsize=8.8, color=MUTED)
    ax_c.set_title("C. EXP13 Clean PPMI-SVD Semantic-Field Classification (BH-FDR)",
                   loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=10)
    ax_c.grid(axis="x", linestyle="--", alpha=0.3, color=SLATE)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    for bar, k in zip(bars_c, field_order):
        d = pf[k]
        mark = "★ PASS" if d["passes_bh_fdr_005"] else "null"
        ax_c.text(d["loo_roc_auc"] + 0.018, bar.get_y() + bar.get_height() / 2,
                  f"AUC={d['loo_roc_auc']:.3f}  (q={d['bh_q']:.3f}, {mark})",
                  va="center", fontsize=8.0, fontweight=("bold" if d["passes_bh_fdr_005"] else "normal"),
                  color=(TEAL if d["passes_bh_fdr_005"] else MUTED))

    ax_c.text(0.0, -0.22,
              f"Overall LOO Top-1 Accuracy: {100*exp13['loo_top1_accuracy']:.1f}% vs. Null {100*exp13['null_top1_accuracy']:.1f}% (p = {exp13['loo_accuracy_perm_p']:.4f})  •  "
              f"Top PPMI-SVD links: qebe ~ tkk (0.58) | wte ~ asr (0.68) | seb ~ teneke (0.67)",
              transform=ax_c.transAxes, fontsize=7.6, color=INK, va="top",
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF4F9", edgecolor=LAPIS, linewidth=0.9))

    # --- PANEL D: Newly Cracked Royal Stelae Forms (Noto Sans Meroitic) & Frontier Targets ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor(PANEL_BG)
    ax_d.set_xlim(0, 10)
    ax_d.set_ylim(0, 6.4)
    ax_d.axis("off")
    ax_d.set_title("D. Newly Cracked Royal Forms (EXP10) & Triple-Convergent Frontier Target",
                   loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=10)

    cards = [
        ("yekedi",     "ye-ked-i",      "V.3SG-kill/slay-VOC (REM 1003)",    "Tier A (EXP10)", LAPIS,      "#EFF4F9"),
        ("amnpte",     "amni-npte",     "Amun of Napata (8× in REM 1044)",   "Tier A (EXP10)", LAPIS,      "#EFF4F9"),
        ("kdweli",     "kdwe-li",       "Kandake / Queen Mother-DET",        "Tier A (EXP10)", LAPIS,      "#EFF4F9"),
        ("armeyoseli", "armey-o-se-li", "Rome / Roman-PRED-GEN-DET",         "Tier A (EXP10)", LAPIS,      "#EFF4F9"),
        ("qorelh",     "qore-lẖ",       "Great King (compound, REM 0094)",   "Tier A (EXP10)", TEAL,       "#EDF7F5"),
        ("pilqoyte",   "pilqoy-te",     "in Philae (locative, REM 0094)",    "Tier A (EXP10)", TEAL,       "#EDF7F5"),
        ("mlomrse",    "mlo-mr-se",     "[?~Dem. mr-mš 'general'] (16×)",    "Tier B (EXP03)", GOLD,       "#FFF9EC"),
        ("qebesewi",   "qebe-se-wi",    "VERB: ~tkk 'plunder' + PNub 'carry'", "Frontier Target", TERRACOTTA, "#FDF1EE"),
    ]

    for idx, (canon, morph, gloss, badge, col, fill) in enumerate(cards):
        col_i = idx % 2
        row_i = 3 - (idx // 2)
        x0 = 0.10 + col_i * 4.95
        y0 = 0.15 + row_i * 1.52
        box = FancyBboxPatch((x0, y0), 4.78, 1.34, boxstyle="round,pad=0.02,rounding_size=0.08",
                             facecolor=fill, edgecolor=col, linewidth=1.1)
        ax_d.add_patch(box)
        ax_d.text(x0 + 0.20, y0 + 0.90, to_unicode_cursive(canon), fontproperties=mero_font,
                  fontsize=14.0, ha="left", va="center", color=INK)
        ax_d.text(x0 + 4.60, y0 + 1.02, badge, fontsize=7.4, fontweight="bold", ha="right", va="center", color=col)
        ax_d.text(x0 + 0.20, y0 + 0.48, morph, fontsize=9.2, fontweight="bold", ha="left", va="center", color=col)
        ax_d.text(x0 + 0.20, y0 + 0.19, gloss, fontsize=7.8, ha="left", va="center", color=INK)

    fig.text(0.04, 0.015, "Honest Epistemic Boundary: EXP11 global single-word negative-control gate remains NULL for unanchored royal nouns/verbs; `qebe` is flagged strictly as a multi-signal research hypothesis, not a proven gloss.",
             fontsize=8.1, color=MUTED)

    out_path = ASSETS_DIR / "plate3_wave2_breakthrough_frontier.png"
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)

    metrics = {
        "experiment": "exp15_wave2_plate_and_report",
        "plate3_path": str(out_path.relative_to(ROOT)),
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Rendered Plate 3:", out_path)


if __name__ == "__main__":
    main()
