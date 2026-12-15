"""EXP32: Publication Plate 6 (`assets/plate6_wave5_napatan_and_scaling.png`) in Noto Sans Meroitic
& Wave 5 Synthesis Metrics (`EXP27`–`EXP32`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_script import to_unicode_cursive

ASSETS_DIR = ROOT / "assets"
PROCESSED_DIR = ROOT / "data" / "processed"
EXP_DIR = Path(__file__).resolve().parent


def main() -> None:
    exp27 = json.loads((ROOT / "experiments" / "exp27_open_epigraphic_scaling_v5" / "metrics.json").read_text(encoding="utf-8"))
    exp28 = json.loads((ROOT / "experiments" / "exp28_napatan_royal_annals_parallel_alignment" / "metrics.json").read_text(encoding="utf-8"))
    exp29 = json.loads((ROOT / "experiments" / "exp29_bayesian_em_cognate_decipherment_non_ps" / "metrics.json").read_text(encoding="utf-8"))
    exp30 = json.loads((ROOT / "experiments" / "exp30_deep_contextual_procrustes_propagation" / "metrics.json").read_text(encoding="utf-8"))
    exp31 = json.loads((ROOT / "experiments" / "exp31_reader_v5_and_complete_rem1003_edition" / "metrics.json").read_text(encoding="utf-8"))

    font_path = ASSETS_DIR / "NotoSansMeroitic-Regular.ttf"
    fm.fontManager.addfont(str(font_path))
    mero_fp = fm.FontProperties(fname=str(font_path))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.facecolor": "#f8fafc",
        "figure.facecolor": "#ffffff",
    })

    fig = plt.figure(figsize=(19.2, 13.4), dpi=180)
    gs = fig.add_gridspec(2, 2, left=0.10, right=0.975, top=0.895, bottom=0.09, wspace=0.26, hspace=0.39)

    fig.suptitle(
        "Meroitic Decipherment Lab — Wave 5 (EXP27–EXP32): External Corpus Scaling, Napatan Parallels & Bayesian EM Gate",
        fontsize=15.5, fontweight="bold", color="#0f172a", y=0.968,
    )
    fig.text(
        0.5, 0.932,
        "Zero Augmentation · Frozen Blind Splits (seed=20261215) · Basque / Finnish / Swahili Negative Controls · 1,000 Permutations + BH-FDR (q < 0.05)",
        ha="center", fontsize=10.5, color="#475569",
    )

    # ── PANEL A: EXP27 Heaps Scaling v1 -> v5 (Surface vs Lemmatized Stems) ─────────
    ax_a = fig.add_subplot(gs[0, 0])
    sc = exp27["scaling_comparison"]
    for key, label, col, ls in [
        ("v1_surface", f"v1 Surface (397 txt, β={sc['v1_surface']['heaps']['beta']:.3f})", "#94a3b8", "--"),
        ("v5_surface", f"v5 Surface (428 txt, β={sc['v5_surface']['heaps']['beta']:.3f})", "#1d4ed8", "-"),
        ("v1_lemmatized_stems", f"v1 Stems (β={sc['v1_lemmatized_stems']['heaps']['beta']:.3f})", "#cbd5e1", "--"),
        ("v5_lemmatized_stems", f"v5 Stems (β={sc['v5_lemmatized_stems']['heaps']['beta']:.3f})", "#0f766e", "-"),
    ]:
        pts = sc[key]["heaps"]["curve_points"]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax_a.plot(xs, ys, linestyle=ls, linewidth=2.3, color=col, marker="o", markersize=4.2, label=label)

    ax_a.set_title("A. EXP27 Epigraphic Scaling (v1 -> v5: +14.7% Clean Tokens, 0 Leakage)", fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax_a.set_xlabel("Clean Non-Lacuna Tokens (N)", fontsize=9.8, color="#1e293b")
    ax_a.set_ylabel("Unique Types / Lemmatized Stems (V)", fontsize=9.8, color="#1e293b")
    ax_a.grid(True, linestyle=":", alpha=0.55)
    ax_a.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    ax_a.text(
        0.97, 0.06,
        f"Recurring stems (freq≥3): {sc['v1_lemmatized_stems']['zipf']['recurring_3plus_types']} → {sc['v5_lemmatized_stems']['zipf']['recurring_3plus_types']} (+47)\n"
        f"Recurring token share: {100*sc['v1_lemmatized_stems']['zipf']['recurring_3plus_token_share']:.1f}% → {100*sc['v5_lemmatized_stems']['zipf']['recurring_3plus_token_share']:.1f}%\n"
        f"Stem hapax stays ~{100*sc['v5_lemmatized_stems']['zipf']['hapax_ratio']:.1f}% (new PNs/toponyms)",
        transform=ax_a.transAxes, ha="right", va="bottom", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0fdfa", edgecolor="#0f766e", alpha=0.95),
    )

    # ── PANEL B: EXP28 Napatan Royal Annals Heatmap (Macro Cosine + DTW z/q) ────────
    ax_b = fig.add_subplot(gs[0, 1])
    stelae = ["REM 1003", "REM 1044", "REM 0094"]
    stela_labels = ["REM 1003\n(Akinidad, 490w)", "REM 1044\n(Taneyidamani, 722w)", "REM 0094\n(Kalabsha, 234w)"]
    annal_keys = list(exp28["napatan_annals_extracted"].keys())
    annal_short = ["Piye\n(721 BCE)", "Tanwetamani\n(663 BCE)", "Aspelta\n(593 BCE)", "Harsiyotef\n(390 BCE)", "Nastasen\n(325 BCE)"]

    macro_mat = np.zeros((len(stelae), len(annal_keys)))
    dtw_z_mat = np.zeros((len(stelae), len(annal_keys)))
    dtw_p_mat = np.zeros((len(stelae), len(annal_keys)))
    for i, rid in enumerate(stelae):
        for j, ak in enumerate(annal_keys):
            cell = exp28["all_stela_vs_napatan_alignments"][rid][ak]
            macro_mat[i, j] = cell["macro_genre_cosine"]
            dtw_z_mat[i, j] = cell["dtw_z"]
            dtw_p_mat[i, j] = cell["dtw_perm_p"]

    im = ax_b.imshow(macro_mat, cmap="YlGnBu", vmin=0.45, vmax=0.90, aspect="auto")
    ax_b.set_xticks(range(len(annal_short)))
    ax_b.set_xticklabels(annal_short, fontsize=8.6)
    ax_b.set_yticks(range(len(stela_labels)))
    ax_b.set_yticklabels(stela_labels, fontsize=8.8)
    for i in range(len(stelae)):
        for j in range(len(annal_keys)):
            val = macro_mat[i, j]
            z = dtw_z_mat[i, j]
            p = dtw_p_mat[i, j]
            txt_col = "#ffffff" if val > 0.72 else "#0f172a"
            ax_b.text(j, i, f"cos={val:.2f}\nz={z:+.2f}\np={p:.2f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_col)
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.042, pad=0.025)
    cbar.set_label("Macro 6-Motif Genre Cosine", fontsize=8.6)
    ax_b.set_title("B. EXP28 Napatan Annals (Budge 1912): High Macro Match, 0/15 DTW BH-FDR", fontsize=11.0, fontweight="bold", color="#0f172a", pad=10)
    ax_b.text(
        0.5, -0.175,
        "Result: Macro themes match strongly (cos=0.77–0.95), but cyclic Meroitic campaign loops fail linear block DTW (best: REM 0094↔Harsiyotef p=0.055, q=0.82).",
        transform=ax_b.transAxes, ha="center", va="top", fontsize=8.0, color="#475569", style="italic",
    )

    # ── PANEL C: EXP29 Bayesian EM Non-ps & EXP30 Procrustes v5 vs Controls ─────────
    ax_c = fig.add_subplot(gs[1, 0])
    # Display z-scores (EXP29 Branch A & B vs controls) and LOO ROC-AUC lift (EXP30) cleanly on dual bars
    ba = exp29["branch_a_native_nes"]
    bb = exp29["branch_b_non_ps_kellia"]
    labels_c = [
        "Pan-NES vs\nSwahili (q=0.003*)",
        "Pan-NES vs\nBasque (q=0.020*)",
        "Pan-NES vs\nFinnish (q=0.372)",
        "Non-ps /p/ vs\nSwahili (q=0.003*)",
        "Non-ps /p/ vs\nBasque (q=0.529)",
        "Non-ps /p/ vs\nFinnish (q=0.637)",
    ]
    z_vals = [
        ba["controls"]["Swahili_UD"]["z_vs_control"],
        ba["controls"]["Basque_UD"]["z_vs_control"],
        ba["controls"]["Finnish_UD"]["z_vs_control"],
        bb["controls"]["Swahili_UD"]["z_vs_control"],
        bb["controls"]["Basque_UD"]["z_vs_control"],
        bb["controls"]["Finnish_UD"]["z_vs_control"],
    ]
    colors_c = ["#0f766e", "#0f766e", "#dc2626", "#2563eb", "#94a3b8", "#dc2626"]
    y_pos = np.arange(len(labels_c))
    bars = ax_c.barh(y_pos, z_vals, color=colors_c, height=0.62, edgecolor="#1e293b", linewidth=0.7)
    ax_c.axvline(0.0, color="#0f172a", linewidth=0.9)
    ax_c.axvline(1.96, color="#0f766e", linestyle="--", linewidth=1.1, label="z = +1.96 (α=0.05)")
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(labels_c, fontsize=8.4)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-1.2, 7.6)
    ax_c.set_xlabel("Paired Permutation z-score (1-to-1 OT EM Target minus Control)", fontsize=9.2)
    ax_c.set_title("C. EXP29 EM Non-ps Gate (0 Validated) & EXP30 Procrustes v5 Audit", fontsize=11.0, fontweight="bold", color="#0f172a", pad=10)
    for bar, z in zip(bars, z_vals):
        xpos = z + 0.14 if z >= 0 else z - 0.14
        ha = "left" if z >= 0 else "right"
        ax_c.text(xpos, bar.get_y() + bar.get_height() / 2, f"{z:+.2f}σ", va="center", ha=ha, fontsize=8.4, fontweight="bold", color="#0f172a")
    ax_c.grid(axis="x", linestyle=":", alpha=0.55)
    ax_c.legend(loc="lower right", fontsize=8.2, frameon=True)
    ax_c.text(
        0.98, 0.45,
        f"EXP30 Procrustes v5 (428 txt):\n"
        f"• Eg AES: AUC={exp30['procrustes_v5_to_egyptian_aes']['loo_roc_auc']:.3f} (p={exp30['procrustes_v5_to_egyptian_aes']['perm_p']:.3f})\n"
        f"• Basque: AUC={exp30['procrustes_v5_to_basque_control']['loo_roc_auc']:.3f} (p={exp30['procrustes_v5_to_basque_control']['perm_p']:.2f})\n"
        f"• Finnish: AUC={exp30['procrustes_v5_to_finnish_control']['loo_roc_auc']:.3f} (p={exp30['procrustes_v5_to_finnish_control']['perm_p']:.2f})\n"
        f"Gate Verdict: Finnish blocks EM\n→ 0 hallucinated Tier B glosses!",
        transform=ax_c.transAxes, ha="right", va="center", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff7ed", edgecolor="#ea580c", alpha=0.95),
    )

    # ── PANEL D: EXP31 Complete REM 1003 (490w) 8-Block Resolution + Meroitic Script ─
    ax_d = fig.add_subplot(gs[1, 1])
    b1003 = exp31["benchmarks"]["rem_1003_fhn_complete"]["per_block_resolution"]
    zones_1003 = exp28["stela_block_zones"]["REM 1003"]
    xs_d = np.arange(8)
    ta_vals = [b["tier_a_pct"] for b in b1003]
    tc_vals = [round(b["tier_ac_pct"] - b["tier_a_pct"], 2) for b in b1003]
    td_vals = [round(100.0 - b["tier_ac_pct"], 2) for b in b1003]

    ax_d.bar(xs_d, ta_vals, color="#0f766e", edgecolor="#ffffff", label="Tier A Confirmed (54.5%)")
    ax_d.bar(xs_d, tc_vals, bottom=ta_vals, color="#3b82f6", edgecolor="#ffffff", label="Tier C Morph Parsed (23.3%)")
    ax_d.bar(xs_d, td_vals, bottom=np.array(ta_vals) + np.array(tc_vals), color="#cbd5e1", edgecolor="#ffffff", label="Tier D Unresolved [?] (22.2%)")

    short_zone = {
        "royal_protocol": "Royal", "divine_cult": "Cult", "geo_itinerary": "Geo",
        "military_action": "War", "captives_tallies": "Spoil", "offerings_endow": "Offer",
    }
    xlabels_d = [f"B{i+1}\n({short_zone.get(zones_1003[i]['napatan_aligned_motif'], '?')})" for i in range(8)]
    ax_d.set_xticks(xs_d)
    ax_d.set_xticklabels(xlabels_d, fontsize=8.5)
    ax_d.set_ylim(0, 118)
    ax_d.set_ylabel("Token Share (%)", fontsize=9.5)
    ax_d.set_title("D. EXP31 Complete REM 1003 (490w, strict_blind, Tier B=0) by Napatan Zone", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
    for i, (a, ac) in enumerate(zip(ta_vals, [b["tier_ac_pct"] for b in b1003])):
        ax_d.text(i, a / 2, f"{a:.0f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#ffffff")
        ax_d.text(i, ac + 2.5, f"{ac:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e3a8a")
    ax_d.legend(loc="upper right", ncol=3, fontsize=7.8, frameon=True, facecolor="#ffffff")
    ax_d.grid(axis="y", linestyle=":", alpha=0.5)

    # Bottom Meroitic Cursive specimen footer rendered in genuine Noto Sans Meroitic (SIL OFL)
    mero_line = f"{to_unicode_cursive('amniren')}  {to_unicode_cursive('qore')}  {to_unicode_cursive('kdke')}  {to_unicode_cursive('akinidd')}  {to_unicode_cursive('pqr')}  {to_unicode_cursive('peseto')}  {to_unicode_cursive('abr')}  {to_unicode_cursive('ked')}  {to_unicode_cursive('kdi')}  {to_unicode_cursive('are')}"
    fig.text(
        0.5, 0.036,
        mero_line,
        ha="center", va="center", fontproperties=mero_fp, fontsize=15.0, color="#0f172a",
    )
    fig.text(
        0.5, 0.012,
        "REM 1003 (Akinidad Stela) Specimen in Noto Sans Meroitic (SIL OFL 1.1): amniren qore kdke akinidd pqr peseto · abr ked · kdi are (Amanirenas, King & Kandake; Akinidad, Prince & Viceroy · slew men · seized women)",
        ha="center", va="center", fontsize=8.5, color="#475569",
    )

    out_png = ASSETS_DIR / "plate6_wave5_napatan_and_scaling.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    summary = {
        "experiment": "exp32_plate6_and_synthesis",
        "plate6_path": str(out_png.relative_to(ROOT)).replace("\\", "/"),
        "plate6_bytes": out_png.stat().st_size,
        "wave5_verdict": {
            "corpus_scaling": f"{exp27['v1_inscriptions']} -> {exp27['v5_inscriptions']} texts ({exp27['v1_clean_tokens']} -> {exp27['v5_clean_tokens']} clean tokens, +{exp27['token_gain_pct']}%)",
            "napatan_macro_match": {k: v["macro_genre_cosine"] for k, v in exp28["best_napatan_match_per_stela"].items()},
            "napatan_dtw_bh_fdr_passes": sum(1 for v in exp28["best_napatan_match_per_stela"].values() if v["passes_bh_fdr_005"]),
            "exp29_em_non_ps_validated_tier_b": exp29["total_validated_tier_b_across_both_branches"],
            "exp30_procrustes_v5_auc": exp30["procrustes_v5_to_egyptian_aes"]["loo_roc_auc"],
            "exp30_procrustes_v5_p": exp30["procrustes_v5_to_egyptian_aes"]["perm_p"],
            "exp31_reader_v5_funerary_ac_pct": exp31["benchmarks"]["blind_test_funerary"]["tier_ac_pct"],
            "exp31_reader_v5_rem1003_complete_490w_ac_pct": exp31["benchmarks"]["rem_1003_fhn_complete"]["tier_ac_pct"],
            "exp31_reader_v5_rem0094_complete_234w_ac_pct": exp31["benchmarks"]["rem_0094_fhn_complete"]["tier_ac_pct"],
        },
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EXP32 Plate 6 rendered cleanly: {out_png} ({out_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
