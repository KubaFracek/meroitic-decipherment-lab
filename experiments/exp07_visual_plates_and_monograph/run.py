"""EXP07: Publication Visual Plates (rendered with SIL OFL Noto Sans Meroitic).

Generates two high-resolution, overlap-free editorial figures in `assets/`:
  1. `assets/plate1_meroitic_script_primer_and_morphology.png`
     - Complete 23-sign Meroitic Hieroglyphic + Cursive chart rendered in Noto Sans Meroitic
     - EXP01 unsupervised branching-entropy suffix discovery & blind ROC-AUC generalization
     - Morphological anatomy & live interlinear showcase of REM 1003 (Akinidad)
  2. `assets/plate2_blind_nes_validation_and_royal_frontier.png`
     - EXP04 Test 1 & Test 2: Proto/Nile Nubian & Old Nubian vs Basque & Finnish controls
     - EXP04 Test 3 (Unanchored Global Null) & EXP03 Egyptian LOO Calibration
     - EXP05 Heaps' Law vocabulary growth & morphological frontier compression
     - EXP06 strict_blind 4-tier resolution across splits & REM 1003 / REM 1044 / REM 0094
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

from src.meroitic_script import MEROITIC_SIGNS, to_unicode_cursive

ASSETS_DIR = ROOT / "assets"
EXP_DIR = Path(__file__).resolve().parent
FONT_PATH = ASSETS_DIR / "NotoSansMeroitic-Regular.ttf"

# Archival Nubian Sandstone & Lapis Palette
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


def render_plate1(exp01: Dict[str, Any], mero_font: font_manager.FontProperties) -> Path:
    fig = plt.figure(figsize=(16.8, 11.8), dpi=220, facecolor=BG)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.0], width_ratios=[1.35, 1.0],
                          left=0.04, right=0.97, top=0.89, bottom=0.055, wspace=0.16, hspace=0.40)

    # Header
    fig.text(0.04, 0.952, "PLATE 1  |  Meroitic Script Primer & Unsupervised Morphological Anatomy",
             fontsize=17, fontweight="bold", color=INK)
    fig.text(0.04, 0.922, "Kingdom of Kush (~300 BCE – 400 CE)  •  Unicode U+10980–U+109B7 rendered in Noto Sans Meroitic (SIL OFL)  •  Zero-Leakage EXP01 Model",
             fontsize=10.5, color=MUTED)

    # --- PANEL A: Complete 23-Sign Meroitic Alphasyllabary ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor(PANEL_BG)
    ax_a.set_xlim(0, 6)
    ax_a.set_ylim(0, 4.35)
    ax_a.axis("off")
    ax_a.set_title("A. Official 23-Sign Meroitic Alphasyllabary (Hieroglyph  |  Cursive)",
                   loc="left", fontsize=12, fontweight="bold", color=INK, pad=10)

    class_colors = {"vowel": TERRACOTTA, "consonant": LAPIS, "syllabic": TEAL}
    class_fills = {"vowel": "#FDF1EE", "consonant": "#EFF4F9", "syllabic": "#EDF7F5"}

    # Draw 6 columns x 4 rows (23 signs + 1 legend cell in slot 24)
    for idx, sign in enumerate(MEROITIC_SIGNS):
        col = idx % 6
        row = 3 - (idx // 6)
        x0, y0 = col + 0.06, row + 0.12
        w, h = 0.88, 0.84
        c = class_colors[sign.sign_class]
        fill = class_fills[sign.sign_class]
        box = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                             facecolor=fill, edgecolor=c, linewidth=1.1)
        ax_a.add_patch(box)

        # Top band: Hieroglyph + Cursive in Noto Sans Meroitic
        ax_a.text(x0 + 0.25, y0 + 0.54, sign.hieroglyph, fontproperties=mero_font,
                  fontsize=18, ha="center", va="center", color=INK)
        ax_a.text(x0 + 0.44, y0 + 0.54, "|", fontsize=10, ha="center", va="center", color=BORDER)
        ax_a.text(x0 + 0.65, y0 + 0.54, sign.cursive, fontproperties=mero_font,
                  fontsize=18, ha="center", va="center", color=c)

        # Bottom labels: scholarly transliteration + IPA
        ax_a.text(x0 + 0.44, y0 + 0.24, sign.scholarly, fontsize=10.5, fontweight="bold",
                  ha="center", va="center", color=INK)
        ax_a.text(x0 + 0.44, y0 + 0.09, sign.ipa_approx, fontsize=7.5,
                  ha="center", va="center", color=MUTED)

    # Slot 24: Legend box
    lx, ly = 5 + 0.06, 0 + 0.12
    lbox = FancyBboxPatch((lx, ly), 0.88, 0.84, boxstyle="round,pad=0.02,rounding_size=0.06",
                          facecolor="#FAF7F0", edgecolor=BORDER, linewidth=1.0)
    ax_a.add_patch(lbox)
    ax_a.text(lx + 0.44, ly + 0.70, "Sign Classes", fontsize=8.5, fontweight="bold", ha="center", color=INK)
    ax_a.text(lx + 0.44, ly + 0.50, "■ 4 Vowels", fontsize=8, ha="center", color=TERRACOTTA, fontweight="bold")
    ax_a.text(lx + 0.44, ly + 0.33, "■ 15 C(a) Signs", fontsize=8, ha="center", color=LAPIS, fontweight="bold")
    ax_a.text(lx + 0.44, ly + 0.16, "■ 4 Syllabics", fontsize=8, ha="center", color=TEAL, fontweight="bold")

    # --- PANEL B: EXP01 Unsupervised Suffix Productivity & Blind ROC-AUC ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor(PANEL_BG)
    top12 = exp01["top20_induced_suffixes"][:12][::-1]
    labels = [f"-{x['suffix']}" for x in top12]
    scores = [x["productivity_score"] for x in top12]
    colors = [LAPIS if x["in_gold_morphology"] else SLATE for x in top12]

    y_pos = np.arange(len(labels))
    bars = ax_b.barh(y_pos, scores, color=colors, height=0.68, edgecolor="none", alpha=0.92)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels, fontsize=10, fontweight="bold", color=INK)
    ax_b.set_xlim(0, 0.96)
    ax_b.set_xlabel("Unsupervised Productivity Score (LBE + Paradigm Breadth + PPMI)", fontsize=9.2, color=MUTED)
    ax_b.set_title("B. EXP01 Unsupervised Suffixes (Fit: explore_train Only)",
                   loc="left", fontsize=12, fontweight="bold", color=INK, pad=10)
    ax_b.grid(axis="x", linestyle="--", alpha=0.35, color=SLATE)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    for bar, item in zip(bars, top12):
        tag = "Gold" if item["in_gold_morphology"] else "Chain/End"
        ax_b.text(bar.get_width() + 0.015, bar.get_y() + bar.get_height() / 2,
                  f"{item['productivity_score']:.3f}  (n={item['n_unique_stems']}, {tag})",
                  va="center", fontsize=8.0, color=INK)

    # Blind generalization callout box inside Panel B (bottom-right area, clean no overlap)
    bf = exp01["blind_eval_funerary"]["boundary_detection"]
    br = exp01["blind_eval_royal"]["boundary_detection"]
    callout = (
        f"Blind Boundary Generalization (1,000 perms):\n"
        f"• Unseen Funerary (Faras/Shablul): AUC = {bf['roc_auc']:.3f}  (BH q = {bf['bh_q_value']:.4f})\n"
        f"• Held-out Royal Stelae (REM 1003/1044/0094): AUC = {br['roc_auc']:.3f}  (BH q = {br['bh_q_value']:.4f})"
    )
    ax_b.text(0.0, -0.19, callout, transform=ax_b.transAxes, fontsize=8.6, color=INK,
              va="top", bbox=dict(boxstyle="round,pad=0.42", facecolor="#FFF9EC", edgecolor=GOLD, linewidth=1.1))

    # --- PANEL C: Morphological Anatomy & Live Interlinear Showcase (REM 1003 + Funerary) ---
    ax_c = fig.add_subplot(gs[1, :])
    ax_c.set_facecolor(PANEL_BG)
    ax_c.set_xlim(0, 10)
    ax_c.set_ylim(0, 4.4)
    ax_c.axis("off")
    ax_c.set_title("C. Morphological Anatomy & Interlinear Showcase — Funerary Formula vs. REM 1003 (Akinidad)",
                   loc="left", fontsize=12, fontweight="bold", color=INK, pad=8)

    # Row 1: Funerary Invocation & Offering Formula
    ax_c.text(0.12, 4.02, "1. Standard Funerary Benediction Formula (e.g., Karanog / Faras Epitaphs):",
              fontsize=10, fontweight="bold", color=LAPIS)
    fun_tokens = [
        ("wos", "wos", "Isis", "Tier A", LAPIS),
        ("asori", "asori", "Osiris", "Tier A", LAPIS),
        ("ato", "ato", "water", "Tier A", LAPIS),
        ("mhe", "mẖe", "abundant", "Tier A", LAPIS),
        ("pshrkete", "psḫr-kete", "give-V.IMP", "Tier A", TEAL),
        ("at", "at", "bread", "Tier A", LAPIS),
        ("mhe", "mẖe", "abundant", "Tier A", LAPIS),
        ("pwrite", "pwri-te", "life/offering-IMP", "Tier A", TEAL),
    ]
    for i, (canon, morph, gloss, tier, col) in enumerate(fun_tokens):
        x = 0.12 + i * 1.21
        box = FancyBboxPatch((x, 2.38), 1.12, 1.42, boxstyle="round,pad=0.02,rounding_size=0.06",
                             facecolor="#F6F8FB", edgecolor=col, linewidth=1.1)
        ax_c.add_patch(box)
        ax_c.text(x + 0.56, 3.46, to_unicode_cursive(canon), fontproperties=mero_font,
                  fontsize=14.5, ha="center", va="center", color=INK)
        ax_c.text(x + 0.56, 3.06, morph, fontsize=9.2, fontweight="bold", ha="center", color=col)
        ax_c.text(x + 0.56, 2.76, gloss, fontsize=8.4, ha="center", color=INK)
        ax_c.text(x + 0.56, 2.51, tier, fontsize=7.4, ha="center", color=MUTED, fontweight="bold")

    # Row 2: REM 1003 Opening Royal Protocol & Captive Tally (blind_test_royal)
    ax_c.text(0.12, 1.98, "2. Held-Out Royal Stela REM 1003 (Amanirenas & Akinidad, blind_test_royal — Opening Protocol & Captive Tally):",
              fontsize=10, fontweight="bold", color=TERRACOTTA)
    roy_tokens = [
        ("qoreli", "qore-li", "ruler-DET", "Tier A", LAPIS),
        ("kdweli", "kdwe-li", "[?]-DET (Kandake?)", "Tier C", GOLD),
        ("yitnidebhel", "yitnide-bḫe-l", "[?]-V.PL.DAT-DET", "Tier C", GOLD),
        ("pqrneyi", "pqr-ne-yi", "prince-SUF-VOC", "Tier A", LAPIS),
        ("pestoneyi", "pesto-ne-yi", "viceroy-SUF-VOC", "Tier A", LAPIS),
        ("qes", "qes", "Kush", "Tier A", LAPIS),
        ("abrsel", "abr-se-l", "man-GEN-DET", "Tier A", LAPIS),
        ("kdisel", "kdise-l", "sister-DET", "Tier A", LAPIS),
    ]
    for i, (canon, morph, gloss, tier, col) in enumerate(roy_tokens):
        x = 0.12 + i * 1.21
        fill = "#FFFBF0" if tier == "Tier C" else "#F6F8FB"
        box = FancyBboxPatch((x, 0.34), 1.12, 1.42, boxstyle="round,pad=0.02,rounding_size=0.06",
                             facecolor=fill, edgecolor=col, linewidth=1.1)
        ax_c.add_patch(box)
        ax_c.text(x + 0.56, 1.42, to_unicode_cursive(canon), fontproperties=mero_font,
                  fontsize=13.5, ha="center", va="center", color=INK)
        ax_c.text(x + 0.56, 1.02, morph, fontsize=8.8, fontweight="bold", ha="center", color=col)
        ax_c.text(x + 0.56, 0.72, gloss, fontsize=8.0, ha="center", color=INK)
        ax_c.text(x + 0.56, 0.47, tier, fontsize=7.4, ha="center", color=MUTED, fontweight="bold")

    fig.text(0.04, 0.015, "Source: meroitic-decipherment-lab (397 clean inscriptions, 0 synthetic copies, 520 explicit lacuna barriers; Noto Sans Meroitic SIL OFL 1.1).",
             fontsize=8.5, color=MUTED)

    out_path = ASSETS_DIR / "plate1_meroitic_script_primer_and_morphology.png"
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)
    return out_path


def render_plate2(
    exp03: Dict[str, Any],
    exp04: Dict[str, Any],
    exp05: Dict[str, Any],
    exp06: Dict[str, Any],
) -> Path:
    fig = plt.figure(figsize=(17.2, 11.6), dpi=220, facecolor=BG)
    gs = fig.add_gridspec(2, 2, left=0.145, right=0.97, top=0.88, bottom=0.10, wspace=0.28, hspace=0.34)

    fig.text(0.04, 0.950, "PLATE 2  |  Blind NES / Old Nubian Validation, Negative Controls & Royal Stelae Frontier",
             fontsize=17, fontweight="bold", color=INK)
    fig.text(0.04, 0.919, "1,000 Monte Carlo Permutations + BH-FDR (q < 0.05) vs. Basque (UD-BDT) & Finnish (UD-TDT)  •  Epistemic Ceiling Analysis",
             fontsize=10.5, color=MUTED)

    # --- PANEL A: EXP04 Test 1 & Test 2 (Anchored Genetic Signal vs Negative Controls) ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor(PANEL_BG)
    t1 = exp04["test1_semantic_core_vocabulary"]
    t2 = exp04["test2_grammatical_suffix_alignment"]

    items_a = [
        ("Proto/Nile Nubian\n(Core Lexicon, n=24)", t1["proto_nile_nubian_cnd"]["effect_delta"], t1["proto_nile_nubian_cnd"]["bh_q_value"], True),
        ("Wider NES (ASJP)\n(Nara/Taman/Nyimang)", t1["wider_nes_asjp_nara_taman_nyimang"]["effect_delta"], t1["wider_nes_asjp_nara_taman_nyimang"]["bh_q_value"], False),
        ("Old Nubian (CND)\n(Core Lexicon, n=24)", t1["old_nubian_cnd"]["effect_delta"], t1["old_nubian_cnd"]["bh_q_value"], False),
        ("Basque Control\n(Core Lexicon, UD-BDT)", t1["control_basque_ud"]["effect_delta"], t1["control_basque_ud"]["bh_q_value"], False),
        ("Finnish Control\n(Core Lexicon, UD-TDT)", t1["control_finnish_ud"]["effect_delta"], t1["control_finnish_ud"]["bh_q_value"], False),
        ("Old Nubian Suffixes\n(7 Core Morphemes)", t2["old_nubian"]["effect_delta"], t2["old_nubian"]["bh_q_value"], True),
        ("Basque Suffixes\n(Control, 7 Morph.)", t2["basque"]["effect_delta"], t2["basque"]["bh_q_value"], False),
        ("Finnish Suffixes\n(Control, 7 Morph.)", t2["finnish"]["effect_delta"], t2["finnish"]["bh_q_value"], False),
    ][::-1]

    y_a = np.arange(len(items_a))
    deltas = [x[1] for x in items_a]
    cols_a = [TEAL if x[3] else (SLATE if "Control" in x[0] or "Basque" in x[0] or "Finnish" in x[0] else GOLD) for x in items_a]
    bars_a = ax_a.barh(y_a, deltas, color=cols_a, height=0.66, alpha=0.92)
    ax_a.axvline(0.0, color=INK, linewidth=1.0)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([x[0] for x in items_a], fontsize=8.5, color=INK)
    ax_a.set_xlim(-0.06, 0.295)
    ax_a.set_xlabel("Excess Phonological Similarity over 1,000-Perm Null (Δ)", fontsize=9.2, color=MUTED)
    ax_a.set_title("A. EXP04 Anchored Genetic Tests vs. Basque & Finnish Controls",
                   loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=10)
    ax_a.grid(axis="x", linestyle="--", alpha=0.35, color=SLATE)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    for bar, (_, d, q, passed) in zip(bars_a, items_a):
        mark = "★ PASS" if passed else "null"
        xpos = max(bar.get_width(), 0) + 0.007
        ax_a.text(xpos, bar.get_y() + bar.get_height() / 2,
                  f"Δ={d:+.3f}  (q={q:.3f}, {mark})",
                  va="center", fontsize=8.0, fontweight=("bold" if passed else "normal"),
                  color=(TEAL if passed else MUTED))

    # --- PANEL B: EXP04 Test 3 (Unanchored Wall) vs EXP03 Egyptian Calibration ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor(PANEL_BG)
    t3 = exp04["test3_blind_royal_unknown_stems"]
    loo = exp03["loo_calibration"]

    cats_b = [
        "EXP03 Egyptian\nTrue Loanwords\n(n=20 LOO)",
        "EXP03 Egyptian\nPermuted Null\n(1,000 perms)",
        "EXP04 Unknown\nRoyal vs Old Nubian\n(N=422)",
        "EXP04 Unknown\nRoyal vs Basque\n(N=422 ctrl)",
        "EXP04 Unknown\nRoyal vs Finnish\n(N=422 ctrl)",
    ]
    vals_b = [
        loo["mean_true_similarity"],
        loo["mean_null_similarity"],
        t3["global_old_nubian_vs_basque"]["mean_a"],
        t3["global_old_nubian_vs_basque"]["mean_b"],
        t3["global_old_nubian_vs_finnish"]["mean_b"],
    ]
    cols_b = [LAPIS, "#B8C4D0", TERRACOTTA, SLATE, SLATE]
    x_b = np.arange(len(cats_b))
    bars_b = ax_b.bar(x_b, vals_b, color=cols_b, width=0.58, alpha=0.92)
    ax_b.axvline(1.5, color=BORDER, linestyle="--", linewidth=1.2)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(cats_b, fontsize=8.0, color=INK)
    ax_b.set_ylim(0, 1.02)
    ax_b.set_ylabel("Mean Phonological Similarity", fontsize=9.2, color=MUTED)
    ax_b.set_title("B. Calibrated Loanwords (EXP03) vs. Unanchored Royal Wall (EXP04)",
                   loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=10)
    ax_b.grid(axis="y", linestyle="--", alpha=0.35, color=SLATE)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    for bar, v in zip(bars_b, vals_b):
        ax_b.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}",
                  ha="center", fontsize=8.8, fontweight="bold", color=INK)

    ax_b.text(0.03, 0.90, f"LOO AUC = {loo['loo_roc_auc']:.3f}\nTop-1 = {100*loo['loo_top1_recall']:.0f}% (p=0.001)",
              transform=ax_b.transAxes, fontsize=8.3, color=LAPIS, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF4F9", edgecolor=LAPIS, linewidth=0.9))
    ax_b.text(0.42, 0.87, "GLOBAL NULL (q = 0.856)\nOld Nubian ≤ Basque & Finnish\n0 validated unanchored cognates",
              transform=ax_b.transAxes, fontsize=8.3, color=TERRACOTTA, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDF1EE", edgecolor=TERRACOTTA, linewidth=0.9))

    # --- PANEL C: EXP05 Heaps' Law Vocabulary Scaling & Morphological Compression ---
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_facecolor(PANEL_BG)
    sc = exp05["scaling_laws"]

    curves = [
        ("Full Corpus — Surface Words", sc["full_corpus_surface"], LAPIS, "-"),
        ("Full Corpus — EXP01 Stripped Stems", sc["full_corpus_exp01_stems"], TEAL, "--"),
        ("Royal 3 Stelae — Surface Words", sc["royal_3stelae_surface"], TERRACOTTA, "-"),
        ("Royal 3 Stelae — EXP01 Stripped Stems", sc["royal_3stelae_exp01_stems"], GOLD, "--"),
    ]
    for label, d, col, ls in curves:
        pts = np.array(d["heaps"]["curve_points"], dtype=float)
        beta = d["heaps"]["beta"]
        hap = 100 * d["zipf"]["hapax_ratio"]
        ax_c.plot(pts[:, 0], pts[:, 1], marker="o", markersize=4.5, linewidth=2.1,
                  linestyle=ls, color=col, label=f"{label}  (β={beta:.2f}, hapax={hap:.1f}%)")

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlabel("Clean Tokens Processed N (log scale)", fontsize=9.2, color=MUTED)
    ax_c.set_ylabel("Unique Types V(N) (log scale)", fontsize=9.2, color=MUTED)
    ax_c.set_title("C. EXP05 Heaps' Law Scaling & Morphological Frontier Compression",
                   loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=10)
    ax_c.grid(True, which="both", linestyle="--", alpha=0.28, color=SLATE)
    ax_c.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FAF7F0", edgecolor=BORDER)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # --- PANEL D: EXP06 strict_blind Token Resolution Across Splits & Royal Stelae ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor(PANEL_BG)
    sp = exp06["split_wide_strict_blind_coverage"]
    by_ed = {r["id"]: r["full_text_strict_blind_fractions"] for r in exp06["benchmark_editions"]}

    rows_d = [
        ("explore_train\n(312 texts)", sp["explore_train"]["tier_fractions_non_lacuna"]),
        ("blind_test_funerary\n(67 unseen texts)", sp["blind_test_funerary"]["tier_fractions_non_lacuna"]),
        ("blind_test_royal\n(18 royal texts)", sp["blind_test_royal"]["tier_fractions_non_lacuna"]),
        ("REM 1003 Akinidad\n(340 tokens)", by_ed["REM 1003"]),
        ("REM 1044 Taneyidamani\n(722 tokens)", by_ed["REM 1044"]),
        ("REM 0094 Kalabsha\n(226 tokens)", by_ed["REM 0094"]),
    ][::-1]

    y_d = np.arange(len(rows_d))
    ta = np.array([100 * r[1]["Tier A"] for r in rows_d])
    tc = np.array([100 * r[1]["Tier C"] for r in rows_d])
    td = np.array([100 * r[1]["Tier D"] for r in rows_d])

    ax_d.barh(y_d, ta, color=LAPIS, height=0.62, label="Tier A: Confirmed Lexicon")
    ax_d.barh(y_d, tc, left=ta, color=GOLD, height=0.62, label="Tier C: Morphologically Parsed [?]-SUF")
    ax_d.barh(y_d, td, left=ta + tc, color="#D5CFC4", height=0.62, label="Tier D: Bare Unresolved [?]")

    for i in range(len(rows_d)):
        ax_d.text(ta[i] / 2, y_d[i], f"{ta[i]:.1f}%", ha="center", va="center", fontsize=8.3, color="white", fontweight="bold")
        ax_d.text(ta[i] + tc[i] / 2, y_d[i], f"{tc[i]:.1f}%", ha="center", va="center", fontsize=8.3, color=INK, fontweight="bold")
        if td[i] >= 10:
            ax_d.text(ta[i] + tc[i] + td[i] / 2, y_d[i], f"{td[i]:.1f}%", ha="center", va="center", fontsize=8.3, color=INK)

    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([r[0] for r in rows_d], fontsize=8.5, color=INK)
    ax_d.set_xlim(0, 100)
    ax_d.set_xlabel("Share of Non-Lacuna Tokens in strict_blind Mode (%)", fontsize=9.2, color=MUTED)
    ax_d.set_title("D. EXP06 strict_blind Token Resolution (Zero Tier B Leakage)",
                   loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=10)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=3, fontsize=8.0, frameon=False)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    fig.text(0.04, 0.016, "Note: Tier B Egyptian/Demotic phonological candidates (14/71 passing EXP03 extreme-value BH-FDR) are strictly quarantined in strict_blind mode.",
             fontsize=8.4, color=MUTED)

    out_path = ASSETS_DIR / "plate2_blind_nes_validation_and_royal_frontier.png"
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)
    return out_path


def main() -> None:
    if not FONT_PATH.exists():
        raise FileNotFoundError(f"Noto Sans Meroitic font missing at {FONT_PATH}")
    mero_font = font_manager.FontProperties(fname=str(FONT_PATH))

    exp01 = load_json(ROOT / "experiments" / "exp01_morphology_and_suffix_segmentation" / "metrics.json")
    exp03 = load_json(ROOT / "experiments" / "exp03_egyptian_loanword_calibration" / "metrics.json")
    exp04 = load_json(ROOT / "experiments" / "exp04_nes_old_nubian_blind_test" / "metrics.json")
    exp05 = load_json(ROOT / "experiments" / "exp05_royal_stelae_frontier" / "metrics.json")
    exp06 = load_json(ROOT / "experiments" / "exp06_meroitic_interlinear_reader" / "metrics.json")

    p1 = render_plate1(exp01, mero_font)
    p2 = render_plate2(exp03, exp04, exp05, exp06)

    metrics = {
        "experiment": "exp07_visual_plates_and_monograph",
        "font": str(FONT_PATH.relative_to(ROOT)),
        "font_license": "SIL Open Font License 1.1",
        "plates": [
            str(p1.relative_to(ROOT)),
            str(p2.relative_to(ROOT)),
        ],
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (EXP_DIR / "notes.md").write_text(
        "# EXP07 — Visual Plates & Final Monograph\n\n"
        f"- Rendered `{metrics['plates'][0]}` using `NotoSansMeroitic-Regular.ttf` (SIL OFL 1.1).\n"
        f"- Rendered `{metrics['plates'][1]}` summarizing EXP03–EXP06 blind validations and scaling laws.\n",
        encoding="utf-8",
    )
    print("Rendered plates:", p1, p2)


if __name__ == "__main__":
    main()
