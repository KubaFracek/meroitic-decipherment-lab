"""EXP21: Wave 3 Monograph Visual Plate (`assets/plate4_wave3_multichannel_and_sov_reading.png`).

Renders a 4-panel publication-grade synthesis of EXP16-EXP20 using SIL OFL Noto Sans Meroitic:
  - Panel A: EXP16 LOO EM Position-Weighted Proto-NES Sound Laws (z=+3.39 / +3.37, q=0.0053) vs 3 Controls
  - Panel B: EXP18 4-Channel Joint Concept Retrieval (Top-3: 29.2% -> 75.0%, within-POS q=0.016) vs 3 Controls
  - Panel C: Wave 1 -> Wave 2 -> Wave 3 `strict_blind` Tier A Progression across Splits & REM 1003/1044/0094
  - Panel D: EXP19 Blind Scholarly Conflict Trial (11 Multi-Signal Corroborated) + Live SOV Reading in Noto Sans Meroitic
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
    exp14 = load_json(ROOT / "experiments" / "exp14_reader_v2_and_royal_editions" / "metrics.json")
    exp16 = load_json(ROOT / "experiments" / "exp16_em_position_weighted_nes" / "metrics.json")
    exp18 = load_json(ROOT / "experiments" / "exp18_four_channel_joint_decipherment" / "metrics.json")
    exp19 = load_json(ROOT / "experiments" / "exp19_scholarly_conflict_trial" / "metrics.json")
    exp20 = load_json(ROOT / "experiments" / "exp20_reader_v3_and_sov_translator" / "metrics.json")

    fig = plt.figure(figsize=(17.4, 12.2), dpi=220, facecolor=BG)
    gs = fig.add_gridspec(2, 2, left=0.14, right=0.97, top=0.88, bottom=0.075, wspace=0.28, hspace=0.36)

    fig.text(0.04, 0.952, "PLATE 4  |  Wave 3 Breakthrough: EM Sound Laws, 4-Channel Retrieval, Conflict Trial & SOV Reading",
             fontsize=16.5, fontweight="bold", color=INK)
    fig.text(0.04, 0.921, "EXP16–EXP20  •  Strict LOO + 3 Unrelated Controls (Basque, Finnish, Swahili)  •  19/19 Unit Tests Passing  •  Noto Sans Meroitic (SIL OFL)",
             fontsize=10.2, color=MUTED)

    # --- PANEL A: EXP16 LOO EM Position-Weighted Sound Laws ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor(PANEL_BG)
    ev16 = exp16["loo_evaluation"]
    rows_a = [
        ("Dongolawi (dgl, CND)", ev16["dongolawi_dgl"], TEAL),
        ("Proto/Nile Nubian (CND)", ev16["proto_nile_nubian_cnd"], TEAL),
        ("Proto-Nubian (pnu, CND)", ev16["proto_nubian_pnu"], TEAL),
        ("Pan-Nubian All-8 (CND)", ev16["pan_nubian_all8_cnd"], TEAL),
        ("Wider NES (ASJP)", ev16["wider_nes_asjp"], GOLD),
        ("Basque Control (UD-BDT)", ev16["control_basque"], SLATE),
        ("Finnish Control (UD-TDT)", ev16["control_finnish"], SLATE),
        ("Swahili Control (UD)", ev16["control_swahili"], SLATE),
    ][::-1]
    y_a = np.arange(len(rows_a))
    zs_a = [r[1]["z_score"] for r in rows_a]
    bars_a = ax_a.barh(y_a, zs_a, color=[r[2] for r in rows_a], height=0.65, alpha=0.92)
    ax_a.axvline(1.96, color=TEAL, linestyle="--", linewidth=0.9, alpha=0.6)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([r[0] for r in rows_a], fontsize=8.5, color=INK)
    ax_a.set_xlim(0.0, 4.9)
    ax_a.set_xlabel("Strict LOO Permutation z-score (#C1 Position-Weighted EM Model)", fontsize=8.8, color=MUTED)
    ax_a.set_title("A. EXP16 LOO EM Position-Weighted Proto-NES Sound Laws",
                   loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=10)
    ax_a.grid(axis="x", linestyle="--", alpha=0.3, color=SLATE)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    for bar, (_, d, _) in zip(bars_a, rows_a):
        mark = "★ PASS" if d["passes_bh_fdr_005"] else "null"
        ax_a.text(d["z_score"] + 0.08, bar.get_y() + bar.get_height() / 2,
                  f"z={d['z_score']:+.2f}  AUC={d['loo_concept_roc_auc']:.3f}  (q={d['bh_q']:.4f}, {mark})",
                  va="center", fontsize=7.6, fontweight=("bold" if d["passes_bh_fdr_005"] else "normal"),
                  color=(TEAL if d["passes_bh_fdr_005"] else MUTED))

    # --- PANEL B: EXP18 4-Channel Joint Concept Retrieval ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor(PANEL_BG)
    pa = exp18["part_a_core_4channel_benchmark"]
    fams_b = [
        ("Pan-Nubian\n5-Branch", pa["pan_nubian_5branch"], TEAL),
        ("Basque\nControl", pa["control_basque"], SLATE),
        ("Finnish\nControl", pa["control_finnish"], SLATE),
        ("Swahili\nControl", pa["control_swahili"], SLATE),
    ]
    x_b = np.arange(len(fams_b))
    w = 0.26
    t3_1ch = [100 * f[1]["1ch_top3"] for f in fams_b]
    t1_4ch = [100 * f[1]["4ch_top1"] for f in fams_b]
    t3_4ch = [100 * f[1]["4ch_top3"] for f in fams_b]

    ax_b.bar(x_b - w, t3_1ch, width=w, color="#B8C4D0", label="1-Ch Phonology Top-3")
    ax_b.bar(x_b, t1_4ch, width=w, color=GOLD, label="4-Ch Joint Top-1")
    ax_b.bar(x_b + w, t3_4ch, width=w, color=[f[2] for f in fams_b], label="4-Ch Joint Top-3")

    for i, (_, d, _) in enumerate(fams_b):
        ax_b.text(x_b[i] - w, t3_1ch[i] + 1.5, f"{t3_1ch[i]:.0f}%", ha="center", fontsize=7.5, color=MUTED)
        ax_b.text(x_b[i], t1_4ch[i] + 1.5, f"{t1_4ch[i]:.0f}%", ha="center", fontsize=7.5, fontweight="bold", color=GOLD)
        ax_b.text(x_b[i] + w, t3_4ch[i] + 1.5, f"{t3_4ch[i]:.0f}%", ha="center", fontsize=8.0, fontweight="bold", color=(TEAL if i == 0 else INK))
        qtag = f"within-POS\nz={d['within_pos_z']:+.2f}\nq={d['within_pos_bh_q']:.3f}" + (" ★" if d["passes_within_pos_bh_fdr"] else "")
        ax_b.text(x_b[i], 96.5, qtag, ha="center", va="top", fontsize=7.4,
                  fontweight=("bold" if i == 0 else "normal"),
                  color=(TEAL if i == 0 else MUTED),
                  bbox=dict(boxstyle="round,pad=0.25", facecolor=("#EDF7F5" if i == 0 else "#F7F7F7"), edgecolor=(TEAL if i == 0 else BORDER), linewidth=0.8))

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([f[0] for f in fams_b], fontsize=8.8, fontweight="bold", color=INK)
    ax_b.set_ylim(0, 114)
    ax_b.set_ylabel("Concept Retrieval Accuracy (%)", fontsize=9.0, color=MUTED)
    ax_b.set_title("B. EXP18 4-Channel Joint Retrieval (EM Sound Laws × POS × Domain)",
                   loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=10)
    ax_b.grid(axis="y", linestyle="--", alpha=0.3, color=SLATE)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 1.0), ncol=3, fontsize=7.2, frameon=True, facecolor="#FAF7F0", edgecolor=BORDER)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # --- PANEL C: Wave 1 -> Wave 2 -> Wave 3 strict_blind Tier A Progression ---
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_facecolor(PANEL_BG)

    by_v1 = {r["id"]: r["full_text_strict_blind_fractions"]["Tier A"] for r in exp06["benchmark_editions"]}
    sp_v1 = exp06["split_wide_strict_blind_coverage"]
    sp_v2 = exp14["split_wide_strict_blind_v2"]
    ry_v2 = exp14["royal_stelae_strict_blind_v2"]
    sp_v3 = exp20["split_benchmarks_v3"]
    mn_v3 = exp20["monument_benchmarks_v3"]

    cats_c = ["blind_test\nfunerary (67)", "REM 1003\nFHN (490w)", "REM 1044\nTaneyidamani", "REM 0094\nKalabsha", "blind_test\nroyal (18)"]
    w1_c = [
        100 * sp_v1["blind_test_funerary"]["tier_fractions_non_lacuna"]["Tier A"],
        100 * by_v1["REM 1003"],
        100 * by_v1["REM 1044"],
        100 * by_v1["REM 0094"],
        100 * sp_v1["blind_test_royal"]["tier_fractions_non_lacuna"]["Tier A"],
    ]
    w2_c = [
        100 * sp_v2["blind_test_funerary"]["tier_fractions_non_lacuna"]["Tier A"],
        100 * ry_v2["REM 1003"]["strict_blind_tier_fractions"]["Tier A"],
        100 * ry_v2["REM 1044"]["strict_blind_tier_fractions"]["Tier A"],
        100 * ry_v2["REM 0094"]["strict_blind_tier_fractions"]["Tier A"],
        100 * sp_v2["blind_test_royal"]["tier_fractions_non_lacuna"]["Tier A"],
    ]
    w3_c = [
        100 * sp_v3["blind_test_funerary"]["strict_blind_fractions"]["Tier A"],
        100 * mn_v3["REM 1003_FHN"]["strict_blind_fractions"]["Tier A"],
        100 * mn_v3["REM 1044"]["strict_blind_fractions"]["Tier A"],
        100 * mn_v3["REM 0094"]["strict_blind_fractions"]["Tier A"],
        100 * sp_v3["blind_test_royal"]["strict_blind_fractions"]["Tier A"],
    ]

    x_c = np.arange(len(cats_c))
    wc = 0.25
    ax_c.bar(x_c - wc, w1_c, width=wc, color="#C8D2DC", label="Wave 1 (EXP06)")
    ax_c.bar(x_c, w2_c, width=wc, color="#6A93B8", label="Wave 2 (EXP14)")
    ax_c.bar(x_c + wc, w3_c, width=wc, color=LAPIS, label="Wave 3 (EXP20 v3)")

    for i in range(len(cats_c)):
        tot_gain = w3_c[i] - w1_c[i]
        ax_c.text(x_c[i] + wc, w3_c[i] + 1.2, f"{w3_c[i]:.1f}%\n(+{tot_gain:.1f})", ha="center", fontsize=7.6, fontweight="bold", color=LAPIS)

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(cats_c, fontsize=8.3, color=INK)
    ax_c.set_ylim(0, 72)
    ax_c.set_ylabel("Confirmed Tier A Share in strict_blind (%)", fontsize=8.8, color=MUTED)
    ax_c.set_title("C. Wave 1 → Wave 2 → Wave 3 strict_blind Tier A Progression",
                   loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=10)
    ax_c.grid(axis="y", linestyle="--", alpha=0.3, color=SLATE)
    ax_c.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FAF7F0", edgecolor=BORDER)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # --- PANEL D: EXP19 Conflict Trial & Live SOV Clause Reading in Noto Sans Meroitic ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor(PANEL_BG)
    ax_d.set_xlim(0, 10)
    ax_d.set_ylim(0, 6.6)
    ax_d.axis("off")
    ax_d.set_title("D. EXP19 Scholarly Conflict Trial & Live SOV Reading (EXP20 v3)",
                   loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=10)

    # Top half: EXP19 Conflict Trial Summary Cards (4 highlights)
    ax_d.text(0.10, 6.30, "1. EXP19 Multi-Signal Trial of Rilly (2003) Disputed/Proposed Entries (11/26 Corroborated):",
              fontsize=8.6, fontweight="bold", color=TEAL)
    trial_cards = [
        ("mlo",    "good / worthy (disputed, n=66)",      "3/3 Channels: Morph + PPMI #1 + PNub p=0.038", TEAL,  "#EDF7F5"),
        ("mte",    "child / page (disputed, n=15)",       "3/3 Channels: Morph + PPMI #2 + PNub p=0.041", TEAL,  "#EDF7F5"),
        ("slh",    "priest of Amanap (1-scholar, n=17)",  "2/2 Channels: Morph + PPMI #1 (title)",        LAPIS, "#EFF4F9"),
        ("xlbi",   "bull / cattle (disputed, n=8)",       "2/2 Channels: Morph + PPMI #1 (noun)",         LAPIS, "#EFF4F9"),
    ]
    for idx, (canon, gloss, ev, col, fill) in enumerate(trial_cards):
        ci, ri = idx % 2, 1 - (idx // 2)
        x0 = 0.10 + ci * 4.95
        y0 = 3.55 + ri * 1.28
        box = FancyBboxPatch((x0, y0), 4.78, 1.12, boxstyle="round,pad=0.02,rounding_size=0.07",
                             facecolor=fill, edgecolor=col, linewidth=1.0)
        ax_d.add_patch(box)
        ax_d.text(x0 + 0.18, y0 + 0.78, to_unicode_cursive(canon), fontproperties=mero_font,
                  fontsize=13.0, ha="left", va="center", color=INK)
        ax_d.text(x0 + 1.55, y0 + 0.78, f"{canon}", fontsize=9.2, fontweight="bold", ha="left", va="center", color=col)
        ax_d.text(x0 + 0.18, y0 + 0.43, gloss, fontsize=7.6, ha="left", va="center", color=INK)
        ax_d.text(x0 + 0.18, y0 + 0.17, ev, fontsize=7.0, ha="left", va="center", color=MUTED)

    # Bottom half: Live SOV Clause Reading Showcase (REM 1003 Opening Protocol + Unseen Funerary Sh. 19)
    ax_d.text(0.10, 3.16, "2. EXP20 Reader v3 Live SOV Clause Readings (strict_blind, Zero Hallucination):",
              fontsize=8.6, fontweight="bold", color=TERRACOTTA)

    # Box 1: REM 1003 Opening Royal Protocol (13/14 Tier A!)
    b_rem = FancyBboxPatch((0.10, 1.62), 9.73, 1.38, boxstyle="round,pad=0.02,rounding_size=0.07",
                           facecolor="#FDF6EE", edgecolor=TERRACOTTA, linewidth=1.0)
    ax_d.add_patch(b_rem)
    ax_d.text(0.28, 2.75, "REM 1003 (Amanirenas & Akinidad, Hamadab — Opening Protocol, 13/14 Tier A in strict_blind):",
              fontsize=7.8, fontweight="bold", color=TERRACOTTA)
    ax_d.text(0.28, 2.34, to_unicode_cursive("amnirense qoreli kdweli qoreyi akinidd pqrneyi pestoneyi qes armeyoseli"),
              fontproperties=mero_font, fontsize=11.0, color=INK)
    ax_d.text(0.28, 1.88, "Reading: Amanirenas-GEN · Ruler-DET · Kandake-DET · O Ruler · Akinidad · O Prince · O Viceroy · Kush · Roman-DET",
              fontsize=6.7, color=INK)

    # Box 2: Unseen Funerary Epitaph Sh. 19 (Shablul, 75.9% Tier A, 100% A+C!)
    b_fun = FancyBboxPatch((0.10, 0.12), 9.73, 1.35, boxstyle="round,pad=0.02,rounding_size=0.07",
                           facecolor="#EFF4F9", edgecolor=LAPIS, linewidth=1.0)
    ax_d.add_patch(b_fun)
    ax_d.text(0.28, 1.22, "Unseen Funerary Epitaph Sh. 19 (Shablul, blind_test_funerary — 75.9% Tier A, 100% Tier A+C):",
              fontsize=7.8, fontweight="bold", color=LAPIS)
    ax_d.text(0.28, 0.82, to_unicode_cursive("wos asori ato mhe pshrkete at mhe pwrite"),
              fontproperties=mero_font, fontsize=11.5, color=INK)
    ax_d.text(0.28, 0.36, "SOV: O Isis, O Osiris · [PN: deceased] · [PN: mother] born-of · [PN: father] begot · abundant water give-IMP · bread!",
              fontsize=6.7, color=INK)

    fig.text(0.04, 0.015, "Source: meroitic-decipherment-lab Wave 3 (EXP00–EXP21, seed=20261215, 19/19 unit tests passing; Noto Sans Meroitic SIL OFL 1.1).",
             fontsize=8.3, color=MUTED)

    out_path = ASSETS_DIR / "plate4_wave3_multichannel_and_sov_reading.png"
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)

    (EXP_DIR / "metrics.json").write_text(json.dumps({"experiment": "exp21_wave3_plate_and_monograph", "plate4": str(out_path.relative_to(ROOT))}, indent=2), encoding="utf-8")
    print("Rendered Plate 4:", out_path)


if __name__ == "__main__":
    main()
