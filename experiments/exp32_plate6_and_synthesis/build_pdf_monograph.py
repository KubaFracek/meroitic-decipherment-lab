r"""Generate a strictly monochrome, publication-grade English academic PDF monograph
summarizing Waves 1-5 (EXP00-EXP32) of `meroitic-decipherment-lab` with embedded
high-DPI Plates (charts/diagrams retain color; all typography, rules, tables,
callouts, and badges are strictly black/white/grayscale in classic booktabs style)
and genuine Noto Sans Meroitic glyphs.

Output:
  d:\Dev\BYBLOS\Meroitic\Meroitic_Decipherment_Lab_Monograph_EXP00_EXP32.pdf
"""

from __future__ import annotations

import base64
import html
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_script import to_unicode_cursive

ASSETS_DIR = ROOT / "assets"
SCRATCH_DIR = ROOT / "scratch"
OUT_PDF = ROOT / "Meroitic_Decipherment_Lab_Monograph_EXP00_EXP32.pdf"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def load_json(rel: str) -> Dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def b64_data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def fmt_p(val: float) -> str:
    return "&lt;0.001" if val < 0.001 else f"{val:.4f}"


def fmt_f(val: float, digits: int = 3) -> str:
    return f"{val:.{digits}f}"


def build_html() -> str:
    m01 = load_json("experiments/exp01_morphology_and_suffix_segmentation/metrics.json")
    m02 = load_json("experiments/exp02_formula_and_syntax_structure/metrics.json")
    m03 = load_json("experiments/exp03_egyptian_loanword_calibration/metrics.json")
    m18 = load_json("experiments/exp18_four_channel_joint_decipherment/metrics.json")
    m19 = load_json("experiments/exp19_scholarly_conflict_trial/metrics.json")
    m22 = load_json("experiments/exp22_rowan_ocp_and_14lang_showdown/metrics.json")
    m24 = load_json("experiments/exp24_clean_procrustes_alignment_audit/metrics.json")
    m27 = load_json("experiments/exp27_open_epigraphic_scaling_v5/metrics.json")
    m28 = load_json("experiments/exp28_napatan_royal_annals_parallel_alignment/metrics.json")
    m29 = load_json("experiments/exp29_bayesian_em_cognate_decipherment_non_ps/metrics.json")
    m30 = load_json("experiments/exp30_deep_contextual_procrustes_propagation/metrics.json")
    m31 = load_json("experiments/exp31_reader_v5_and_complete_rem1003_edition/metrics.json")

    font_uri = b64_data_uri(ASSETS_DIR / "NotoSansMeroitic-Regular.ttf", "font/ttf")
    plates = {
        1: b64_data_uri(ASSETS_DIR / "plate1_meroitic_script_primer_and_morphology.png", "image/png"),
        2: b64_data_uri(ASSETS_DIR / "plate2_blind_nes_validation_and_royal_frontier.png", "image/png"),
        4: b64_data_uri(ASSETS_DIR / "plate4_wave3_multichannel_and_sov_reading.png", "image/png"),
        5: b64_data_uri(ASSETS_DIR / "plate5_wave4_ultimate_ceiling.png", "image/png"),
        6: b64_data_uri(ASSETS_DIR / "plate6_wave5_napatan_and_scaling.png", "image/png"),
    }

    # Table 2: 15-language showdown rows (EXP22)
    sd_rows_html = []
    for idx, row in enumerate(m22["showdown_14_languages"], start=1):
        fam = row["family_group"]
        lbl = row["label"]
        badge_cls = "badge-solid" if row["passes_bh_fdr_005"] else "badge-outline"
        verdict = "PASS (q&lt;0.05)" if row["passes_bh_fdr_005"] else "NULL"
        tr_cls = ' class="row-emph"' if row["passes_bh_fdr_005"] else ""
        sd_rows_html.append(
            f"<tr{tr_cls}>"
            f"<td class='num'>{idx}</td>"
            f"<td><strong>{html.escape(lbl)}</strong></td>"
            f"<td>{html.escape(fam)}</td>"
            f"<td class='num'>{row['n_concepts']}</td>"
            f"<td class='num'><strong>{row['z_score']:+.2f}&sigma;</strong></td>"
            f"<td class='num'>{fmt_p(row['perm_p'])}</td>"
            f"<td class='num'>{fmt_p(row['bh_q'])}</td>"
            f"<td><span class='badge {badge_cls}'>{verdict}</span></td>"
            f"</tr>"
        )

    # Table 4: 10-stem 3-way convergence matrix (EXP30)
    en_notes = {
        "qebe": "Verbal/action profile in military-tribute clauses (AES <em>swḏ</em> 'hand over'); EM rejected",
        "seb": "High-frequency royal/sacral nominal or particle (AES <em>nṯr</em> 'god', <em>pt</em> 'sky')",
        "wte": "Coordination/offering neighborhood (<em>kelw</em>, <em>asr</em> 'meat'); no EM convergence",
        "yitnide": "Near <em>tkk</em> ('plunder', 0.81) and AES <em>wꜣst</em> ('Thebes'); single royal token",
        "trodeb": "Court/administrative cluster: <em>kdke</em> ('Kandake', 0.77) + AES <em>jdnw</em> ('deputy')",
        "kek": "Strong sacral/cult cluster in REM 1044: <em>mk</em> ('god', 0.87) + AES <em>pt</em> ('sky', 0.90)",
        "ihlhto": "Strong royal/Kushite cluster: <em>qes</em> ('Kush', 0.89) + Egyptian royal names",
        "aleqese": "Near <em>are</em> ('take/receive', 0.80) + AES <em>tꜣ</em> ('land/earth', 0.76)",
        "wse": "Toponymic/administrative cluster: <em>yireqw</em>, <em>adere</em> + AES <em>jdnw</em> ('deputy')",
        "eqe": "High-frequency stem in REM 1003/1044 (cult/offering zones); broad semantic spread",
    }
    conv_rows_html = []
    for row in m30["three_way_convergence_matrix"]:
        st = row["stem"]
        conv_rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(st)}</code></td>"
            f"<td>{html.escape(row['exp28_napatan_zone'])}</td>"
            f"<td>{html.escape(row['exp29_em_pan_nes'])}</td>"
            f"<td>{html.escape(row['exp30_meroitic_v5_nn'])}</td>"
            f"<td>{html.escape(row['exp30_egyptian_aes_nn'])}</td>"
            f"<td>{en_notes.get(st, 'Unvalidated hypothesis')} <span class='badge badge-outline'>[?]</span></td>"
            f"</tr>"
        )

    hero_mero = (
        f"{to_unicode_cursive('amniren')}  {to_unicode_cursive('qore')}  {to_unicode_cursive('kdke')}  "
        f"{to_unicode_cursive('akinidd')}  {to_unicode_cursive('pqr')}  {to_unicode_cursive('peseto')}"
    )
    clause1_mero = (
        f"{to_unicode_cursive('amniren')} ⁝ {to_unicode_cursive('qore')} ⁝ {to_unicode_cursive('kdke')} ⁝ "
        f"{to_unicode_cursive('akinidd')} ⁝ {to_unicode_cursive('pqr')} ⁝ {to_unicode_cursive('peseto')}"
    )
    clause2_mero = (
        f"{to_unicode_cursive('abr')} ⁝ {to_unicode_cursive('ked')} ⁝ {to_unicode_cursive('kdi')} ⁝ {to_unicode_cursive('are')}"
    )
    funerary_mero = (
        f"{to_unicode_cursive('wos')} ⁝ {to_unicode_cursive('asori')} ⁝ {to_unicode_cursive('ato')} ⁝ "
        f"{to_unicode_cursive('mhe')} ⁝ {to_unicode_cursive('pshrkete')}"
    )

    v1_n = m27["v1_inscriptions"]
    v5_n = m27["v5_inscriptions"]
    v1_tok = m27["v1_clean_tokens"]
    v5_tok = m27["v5_clean_tokens"]
    auc_fun = m01["blind_eval_funerary"]["boundary_detection"]["roc_auc"]
    auc_roy = m01["blind_eval_royal"]["boundary_detection"]["roc_auc"]
    oov_roy = m02["cross_genre_overlap"]["blind_royal_oov_rate_vs_train"] * 100.0
    eg_auc = m03["loo_calibration"]["loo_roc_auc"]
    eg_pass = m03["blind_screening"]["n_passing_bh_fdr_005"]
    eg_tot = m03["blind_screening"]["n_unconfirmed_recurring_screened"]
    ocp_tr = m22["rowan_ocp_audit"]["explore_train"]["oe_homorganic_ratio"]
    ocp_fn = m22["rowan_ocp_audit"]["blind_test_funerary"]["oe_homorganic_ratio"]
    ocp_ry = m22["rowan_ocp_audit"]["blind_test_royal"]["oe_homorganic_ratio"]
    phon_auc = m22["native_vs_egyptian_phonotactic_classifier"]["loo_roc_auc"]
    ch4_top3 = m18["part_a_core_4channel_benchmark"]["pan_nubian_5branch"]["4ch_top3"] * 100.0
    ch4_z = m18["part_a_core_4channel_benchmark"]["pan_nubian_5branch"]["within_pos_z"]
    ch4_q = m18["part_a_core_4channel_benchmark"]["pan_nubian_5branch"]["within_pos_bh_q"]
    conf_n = len(m19["corroborated_multi_signal"])
    proc_v1_auc = m24["meroitic_to_egyptian_aes"]["loo_roc_auc"]
    proc_v1_q = m24["meroitic_to_egyptian_aes"]["bh_q"]
    proc_v5_auc = m30["procrustes_v5_to_egyptian_aes"]["loo_roc_auc"]
    proc_v5_p = m30["procrustes_v5_to_egyptian_aes"]["perm_p"]
    proc_v5_q = m30["procrustes_v5_to_egyptian_aes"]["bh_q"]
    r31_fun = m31["benchmarks"]["blind_test_funerary"]
    r31_1003 = m31["benchmarks"]["rem_1003_fhn_complete"]
    r31_0094 = m31["benchmarks"]["rem_0094_fhn_complete"]
    r31_1044 = m31["benchmarks"]["rem_1044_complete"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Computational Analysis of the Meroitic Language (EXP00–EXP32)</title>
<style>
  @font-face {{
    font-family: "NotoSansMeroitic";
    src: url("{font_uri}") format("truetype");
    font-weight: normal;
    font-style: normal;
  }}

  @page {{
    size: A4 portrait;
    margin: 20mm 18mm 20mm 18mm;
    @top-left {{
      content: "MEROITIC COMPUTATIONAL DECIPHERMENT LAB (EXP00–EXP32) · RESEARCH MONOGRAPH";
      font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
      font-size: 7.4pt;
      color: #555555;
      letter-spacing: 0.4px;
      border-bottom: 0.5pt solid #bbbbbb;
      padding-bottom: 3pt;
      width: 100%;
    }}
    @bottom-left {{
      content: "Zero Augmentation · Frozen Blind Holdouts (seed=20261215) · BH-FDR (q < 0.05)";
      font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
      font-size: 7.4pt;
      color: #555555;
      border-top: 0.5pt solid #bbbbbb;
      padding-top: 3pt;
    }}
    @bottom-right {{
      content: "Page " counter(page) " / " counter(pages);
      font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
      font-size: 7.4pt;
      font-weight: 600;
      color: #111111;
      border-top: 0.5pt solid #bbbbbb;
      padding-top: 3pt;
    }}
  }}

  @page :first {{
    margin: 15mm 18mm 14mm 18mm;
    @top-left {{ content: ""; border: none; }}
    @bottom-left {{ content: ""; border: none; }}
    @bottom-right {{ content: ""; border: none; }}
  }}

  * {{ box-sizing: border-box; }}

  body {{
    font-family: "Georgia", "Cambria", "Times New Roman", serif;
    font-size: 9.8pt;
    line-height: 1.50;
    color: #111111;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}

  /* ── Title Page (Strictly Monochrome Academic Typography) ─────── */
  .title-page {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    height: 265mm;
  }}

  .masthead {{
    border-top: 2.5pt solid #000000;
    border-bottom: 0.7pt solid #444444;
    padding: 5.5pt 0;
    display: flex;
    justify-content: space-between;
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 7.8pt;
    color: #333333;
    text-transform: uppercase;
    letter-spacing: 0.7px;
  }}

  .hero-block {{
    margin-top: 10pt;
    padding: 13pt 16pt;
    background: #f7f7f7;
    border-top: 0.8pt solid #cccccc;
    border-bottom: 0.8pt solid #cccccc;
    border-left: 3.5pt solid #111111;
  }}

  .hero-mero-glyphs {{
    font-family: "NotoSansMeroitic", serif;
    font-size: 18pt;
    color: #000000;
    letter-spacing: 2.2px;
    margin-bottom: 3pt;
    text-align: left;
  }}

  .hero-mero-caption {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.5pt;
    color: #444444;
    margin-bottom: 9pt;
    text-align: left;
  }}

  h1.doc-title {{
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 19pt;
    line-height: 1.18;
    color: #000000;
    margin: 0 0 6pt 0;
    text-align: left;
    font-weight: 700;
  }}

  .doc-subtitle {{
    font-family: "Georgia", serif;
    font-size: 9.8pt;
    line-height: 1.38;
    color: #2b2b2b;
    margin: 0 0 7pt 0;
    text-align: left;
    font-style: italic;
  }}

  .author-line {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.3pt;
    color: #111111;
    text-align: left;
    margin: 0;
  }}

  .meta-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7pt;
    margin: 9pt 0;
  }}

  .kpi-card {{
    background: #ffffff;
    border: 0.7pt solid #bbbbbb;
    border-top: 2.2pt solid #111111;
    padding: 6.5pt 8pt;
    text-align: left;
  }}

  .kpi-val {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 11.8pt;
    font-weight: 800;
    color: #000000;
    line-height: 1.15;
  }}

  .kpi-lbl {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.1pt;
    color: #444444;
    margin-top: 2.5pt;
    line-height: 1.22;
  }}

  .abstract-box {{
    border-top: 1pt solid #111111;
    border-bottom: 1pt solid #111111;
    background: #ffffff;
    padding: 9pt 10pt;
    margin: 6pt 0 8pt 0;
  }}

  .abstract-box h3 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.4pt;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    color: #000000;
    margin: 0 0 4pt 0;
  }}

  .abstract-box p {{
    font-size: 8.55pt;
    line-height: 1.38;
    margin: 0 0 4.5pt 0;
  }}

  .abstract-box p:last-child {{ margin-bottom: 0; }}

  .rules-box {{
    background: #f5f5f5;
    border: 0.7pt solid #cccccc;
    border-left: 3pt solid #222222;
    padding: 7.5pt 11pt;
    margin-bottom: 6pt;
  }}

  .rules-box h4 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.0pt;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: #000000;
    margin: 0 0 3.5pt 0;
  }}

  .rules-box ul {{
    margin: 0;
    padding-left: 13pt;
    font-size: 8.05pt;
    line-height: 1.34;
  }}

  .rules-box li {{ margin-bottom: 2pt; }}

  .title-footer {{
    border-top: 0.8pt solid #444444;
    padding-top: 6pt;
    display: flex;
    justify-content: space-between;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.5pt;
    color: #333333;
  }}

  /* ── Section Headings & Typography ────────────────────────────── */
  h2 {{
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 13.0pt;
    font-weight: 700;
    color: #000000;
    border-bottom: 1.2pt solid #111111;
    padding-bottom: 3pt;
    margin: 15pt 0 8pt 0;
    break-after: avoid;
    page-break-after: avoid;
    text-align: left;
  }}

  h3 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10.0pt;
    font-weight: 700;
    color: #111111;
    margin: 10pt 0 4.5pt 0;
    break-after: avoid;
    page-break-after: avoid;
    text-align: left;
  }}

  p {{ margin: 0 0 7pt 0; }}

  ul, ol {{
    margin: 0 0 8pt 0;
    padding-left: 16pt;
  }}

  li {{ margin-bottom: 3pt; }}

  code {{
    font-family: "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 8.3pt;
    background: #f0f0f0;
    padding: 0.4pt 2.6pt;
    border: 0.3pt solid #dcdcdc;
    color: #000000;
  }}

  /* ── Monochrome Callouts ──────────────────────────────────────── */
  .callout {{
    padding: 8pt 11pt;
    margin: 9pt 0;
    background: #f7f7f7;
    border: 0.7pt solid #bbbbbb;
    border-left: 3.2pt solid #111111;
    font-size: 9.0pt;
    line-height: 1.44;
    break-inside: avoid;
    page-break-inside: avoid;
  }}

  .callout-title {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-weight: 700;
    font-size: 8.5pt;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 3.5pt;
    color: #000000;
  }}

  /* ── LaTeX Booktabs Monochrome Tables ─────────────────────────── */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6pt 0 11pt 0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.9pt;
    line-height: 1.32;
    border-top: 1.4pt solid #000000;
    border-bottom: 1.4pt solid #000000;
    break-inside: avoid;
    page-break-inside: avoid;
  }}

  table.allow-break {{
    break-inside: auto;
    page-break-inside: auto;
  }}

  thead {{ display: table-header-group; }}
  tr {{ break-inside: avoid; page-break-inside: avoid; }}

  th {{
    background: #efefef;
    color: #000000;
    font-weight: 700;
    text-align: left;
    padding: 5pt 6pt;
    border-bottom: 0.9pt solid #000000;
  }}

  th code {{
    background: #e2e2e2;
    border-color: #c8c8c8;
    color: #000000;
  }}

  td {{
    padding: 4.1pt 6pt;
    border-bottom: 0.4pt solid #d4d4d4;
    vertical-align: top;
    text-align: left;
    color: #111111;
  }}

  tbody tr:nth-child(even) {{ background: #fafafa; }}
  tbody tr.row-emph {{ background: #efefef; }}

  th.num, td.num {{ text-align: right; white-space: nowrap; }}

  .table-caption {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.2pt;
    font-weight: 700;
    color: #111111;
    margin: 7pt 0 2.5pt 0;
    break-after: avoid;
    page-break-after: avoid;
    text-align: left;
  }}

  /* ── Monochrome Badges ────────────────────────────────────────── */
  .badge {{
    display: inline-block;
    padding: 0.8pt 4pt;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 6.9pt;
    font-weight: 700;
    white-space: nowrap;
    letter-spacing: 0.2px;
  }}
  .badge-solid {{ background: #111111; color: #ffffff; border: 0.5pt solid #111111; }}
  .badge-outline {{ background: #ffffff; color: #222222; border: 0.6pt solid #555555; }}
  .badge-gray {{ background: #e5e5e5; color: #111111; border: 0.5pt solid #888888; }}

  /* ── Figures / Plates (Charts & Diagrams Retain Original Color) ─ */
  figure {{
    margin: 9pt 0 11pt 0;
    padding: 6pt;
    background: #ffffff;
    border: 0.6pt solid #888888;
    break-inside: avoid;
    page-break-inside: avoid;
  }}

  figure img {{
    display: block;
    width: 100%;
    max-height: 145mm;
    object-fit: contain;
    height: auto;
  }}

  figcaption {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.8pt;
    line-height: 1.38;
    color: #222222;
    margin-top: 5.5pt;
    border-top: 0.4pt solid #dddddd;
    padding-top: 4pt;
    text-align: left;
  }}

  /* ── Interlinear Specimen Boxes (Monochrome) ──────────────────── */
  .specimen-box {{
    background: #fafafa;
    border: 0.7pt solid #bbbbbb;
    border-left: 3pt solid #111111;
    padding: 7.5pt 11pt;
    margin: 7.5pt 0;
    break-inside: avoid;
  }}

  .specimen-mero {{
    font-family: "NotoSansMeroitic", serif;
    font-size: 13.5pt;
    color: #000000;
    margin-bottom: 3pt;
    letter-spacing: 1.2px;
  }}

  .specimen-tr {{
    font-family: "Consolas", monospace;
    font-size: 8.3pt;
    color: #222222;
    margin-bottom: 2.5pt;
  }}

  .specimen-en {{
    font-family: "Georgia", serif;
    font-size: 8.8pt;
    color: #111111;
  }}

  .page-break {{ page-break-before: always; break-before: page; }}
</style>
</head>
<body>

<!-- ═══════════════════════════════════════════════════════════════════════ -->
<!-- TITLE PAGE                                                              -->
<!-- ═══════════════════════════════════════════════════════════════════════ -->
<section class="title-page">
  <div>
    <div class="masthead">
      <span>Meroitic Computational Decipherment Laboratory · Series EXP00–EXP32</span>
      <span>Research Monograph · December 2026</span>
    </div>

    <div class="hero-block">
      <div class="hero-mero-glyphs">{hero_mero}</div>
      <div class="hero-mero-caption">
        Royal Stela <code>REM 1003</code> (Akinidad Stela, Hamadab) in Unicode <code>U+109A0–U+109B7</code> (<em>Noto Sans Meroitic</em>, SIL OFL):
        <em>amniren qore kdke akinidd pqr peseto</em> — "Queen Amanirenas, King and Kandake; Prince Akinidad, Prince and Viceroy".
      </div>
      <h1 class="doc-title">Computational Analysis of the Meroitic Language (Kingdom of Kush, ca. 300 BCE – 400 CE)</h1>
      <p class="doc-subtitle">
        Synthesis of Five Reproducible Experimental Waves (<code>EXP00</code>–<code>EXP32</code>): Zero-Augmentation Epigraphic Auditing,
        Unsupervised Agglutinative Morphology, a 15-Language Blind Phylogenetic Showdown (Rilly vs. Rowan), Egyptian-Demotic Loanword Calibration,
        Clean Procrustes Alignment, Napatan Royal Parallels, and Deterministic Interlinear Reader <code>v5</code>.
      </p>
      <p class="author-line"><strong>Author:</strong> Jakub Frąckiewicz · <code>https://github.com/KubaFracek/meroitic-decipherment-lab</code></p>
    </div>

    <div class="meta-grid">
      <div class="kpi-card">
        <div class="kpi-val">{v5_n} / {v5_tok:,}</div>
        <div class="kpi-lbl">Unique inscriptions &amp; clean tokens (<code>v5</code>, <strong>0%</strong> augmentation)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">AUC {fmt_f(auc_fun)} / {fmt_f(auc_roy)}</div>
        <div class="kpi-lbl">Blind morphology boundary split: funerary / royal (<code>q = 0.001</code>)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">#1–#6 NES (z=+3.66)</div>
        <div class="kpi-lbl">15-language showdown: Dongolawi <code>q=0.0075</code>; Beja #15 (<code>z=&minus;1.43</code>)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">0 Hallucinations</div>
        <div class="kpi-lbl">Unanchored royal words passing BH-FDR (<code>31/31</code> unit tests OK)</div>
      </div>
    </div>

    <div class="abstract-box">
      <h3>Abstract</h3>
      <p>
        This monograph synthesizes <strong>33 fully reproducible computational experiments (<code>EXP00</code>–<code>EXP32</code>)</strong> investigating the
        <strong>Meroitic language</strong> of ancient Kush, whose 23-sign alphasyllabary was phonetically deciphered by F. Ll. Griffith in 1911, yet whose
        long royal narrative stelae (<code>REM 1003</code> Akinidad, <code>REM 1044</code> Taneyidamani, <code>REM 0094</code> Kalabsha) remain roughly 75–80% untranslated.
        Auditing prior computational resources revealed that the widely cited 2025 training file <code>mero-corpus.txt</code> (18,090 lines) consists of ~98% synthetically name-swapped duplicates (~27&times; duplication).
        We construct a clean, zero-augmentation epigraphic corpus (<code>v1</code>: 397 unique texts / 7,068 clean tokens; <code>v5</code>: 428 texts / 8,110 tokens) enforcing explicit stone-lacuna barriers (<code>&#9633;</code>) and site-disjoint frozen blind holdouts (<code>seed=20261215</code>).
      </p>
      <p>
        Applying unrelated agglutinative negative controls (Basque UD-BDT, Finnish UD-TDT, Swahili UD), 1,000 Monte Carlo permutations, and Benjamini-Hochberg FDR (<code>q &lt; 0.05</code>),
        we establish <strong>five verified empirical results</strong>: (1) unsupervised agglutinative suffix boundary segmentation generalizes blindly across genres at <code>ROC-AUC = 0.933</code> (funerary) and <code>0.902</code> (royal);
        (2) Late Egyptian/Demotic loanword calibration achieves <code>LOO AUC = 0.973</code> (14/71 unconfirmed candidates pass an extreme-value <code>max-of-500</code> null);
        (3) a 15-language blind test resolves the <strong>Rilly (Northern East Sudanic) vs. Rowan (Afro-Asiatic)</strong> debate — confirming Rowan's homorganic OCP constraint (<code>q = 0.001</code>) while ranking Nubian/NES languages <code>#1–#6</code> (Dongolawi <code>z = +3.66, q = 0.0075</code>) and every Afro-Asiatic language null (Beja last at <code>#15, z = &minus;1.43</code>);
        (4) clean zero-augmentation Orthogonal Procrustes aligns Meroitic to Egyptian AES (<code>AUC = 0.742, q = 0.006</code> on <code>v1</code>), and multi-channel adjudication corroborates 11/26 contested scholarly glosses (including <code>mlo</code> and <code>mte</code>);
        (5) deterministic Reader <code>v5</code> (contextual WSD, syntactic onomastic frames, and native <code>ps-</code> verbal prefix parsing) achieves <code>58.1%</code> Tier A / <code>82.2%</code> A+C on unseen cemeteries and <code>54.5%</code> Tier A / <code>77.8%</code> A+C across the complete 490-word <code>REM 1003</code> stela in <code>strict_blind</code> mode (<code>Tier B = 0</code>).
        Conversely, rigorous negative-control gates define an <strong>epistemic ceiling</strong>: unanchored cognate EM (<code>EXP29</code>) and linear block DTW against Napatan Egyptian annals (<code>EXP28</code>) yield <strong>0 newly proven royal words</strong> surviving all BH-FDR gates.
      </p>
    </div>

    <div class="rules-box">
      <h4>Five Non-Negotiable Scientific Protocols (Enforced Across EXP00–EXP32)</h4>
      <ul>
        <li><strong>Zero Synthetic Augmentation:</strong> Every REM inscription appears exactly once; ~98% name-swapped synthetic lines are strictly rejected in <code>EXP00</code>.</li>
        <li><strong>Frozen Blind Holdouts Prior to Modeling:</strong> <code>splits.json</code> (312 train / 67 site-disjoint blind funerary / 18 blind royal stelae; <code>seed=20261215</code>) is locked permanently before any feature induction.</li>
        <li><strong>Explicit Lacuna Barriers (<code>&#9633;</code>):</strong> No bigram, PPMI-SVD window, WSD rule, or syntactic slot is allowed to cross damaged stone gaps.</li>
        <li><strong>Negative Controls &amp; BH-FDR:</strong> Every cross-lingual test is benchmarked against size- and skeleton-length-matched Basque, Finnish, and Swahili controls with 1,000 permutations and BH-FDR (<code>q &lt; 0.05</code>).</li>
        <li><strong>Brutal Scientific Honesty:</strong> Strict separation of Tier A (Rilly/Griffith consensus), Tier B (BH-FDR candidates, quarantined in <code>strict_blind</code>), Tier C (morphological parse), and Tier D (<code>[?]</code> / null results reported explicitly as <code>0</code>).</li>
      </ul>
    </div>
  </div>

  <div class="title-footer">
    <span>Code: MIT · Monograph &amp; Plates: CC BY 4.0 · Font: Noto Sans Meroitic (SIL OFL 1.1)</span>
    <span><code>compileall = 0</code> · <code>31/31 unittest OK</code> · <code>MANIFEST.sha256</code></span>
  </div>
</section>

<!-- ═══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 1: CORPUS AUDIT & SCALING                                       -->
<!-- ═══════════════════════════════════════════════════════════════════════ -->
<h2>1. Epigraphic Corpus Audit, Anti-Leakage Protocol, and Scaling (EXP00, EXP05, EXP27)</h2>

<p>
  Computational analysis of low-resource ancient scripts fails immediately when training and evaluation splits are contaminated by duplicate or synthetically generated inscriptions.
  In <code>EXP00</code>, an audit of publicly released Meroitic NLP files revealed that the 18,090-line <code>mero-corpus.txt</code> file (Otten &amp; Anastasopoulos, ACL ALP 2025) consists of approximately <strong>98% synthetically name-swapped copies</strong> (~27&times; duplication of underlying funerary templates).
  Training distributional models or evaluating morphological/cross-lingual generalization on such data causes severe train–test leakage.
</p>

<p>
  We therefore assembled a clean, deduplicated canonical corpus (<code>meroitic_corpus.json</code>, <code>v1</code>: <strong>{v1_n}</strong> unique inscriptions, <strong>{v1_tok:,}</strong> clean tokens, <strong>520</strong> explicit <code>&#9633;</code> stone-lacuna barriers) integrating CC BY 4.0 Griffith transcriptions and the <em>Fontes Historiae Nubiorum</em> (FHN) text of King Taneyidamani's Great Stela (<code>REM 1044</code>).
  Prior to modeling, we froze <code>data/processed/splits.json</code> (<code>seed=20261215</code>): <code>explore_train</code> (312 funerary texts, 3,974 tokens), 100% cemetery-disjoint <code>blind_test_funerary</code> (67 unseen epitaphs from held-out sites including Faras and Shablul, 1,323 tokens), and <code>blind_test_royal</code> (18 royal/monumental texts including <code>REM 1003</code>, <code>REM 1044</code>, and <code>REM 0094</code>, 1,771 tokens).
  In Wave 5 (<code>EXP27</code>), adding <strong>31 deduplicated open Millet/Gebel Adda inscriptions</strong> plus full modern FHN witnesses for <code>REM 1003</code> (490w) and <code>REM 0094</code> (234w) scaled the corpus to <code>corpus_v5_scaled.json</code> (<strong>{v5_n}</strong> unique texts, <strong>{v5_tok:,}</strong> clean tokens, <strong>+{fmt_f(m27['token_gain_pct'], 2)}%</strong>) with verified <strong>zero leakage</strong> into held-out splits.
</p>

<div class="table-caption">Table 1. Heaps' and Zipf's scaling laws before and after Wave 5 epigraphic expansion (EXP05, EXP27).</div>
<table>
  <thead>
    <tr>
      <th>Corpus Version &amp; Representation</th>
      <th class="num">Inscriptions</th>
      <th class="num">Clean Tokens</th>
      <th class="num">Unique Types / Stems</th>
      <th class="num">Heaps &beta;</th>
      <th class="num">Zipf &alpha;</th>
      <th class="num">Hapax Ratio</th>
      <th class="num">Recurring &ge;3&times; (Token Share)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>v1</code> Surface Wordforms (EXP00)</td>
      <td class="num">{v1_n}</td>
      <td class="num">{v1_tok:,}</td>
      <td class="num">{m27['scaling_comparison']['v1_surface']['heaps']['n_types']:,}</td>
      <td class="num">{fmt_f(m27['scaling_comparison']['v1_surface']['heaps']['beta'])}</td>
      <td class="num">{fmt_f(m27['scaling_comparison']['v1_surface']['zipf']['alpha'])}</td>
      <td class="num">{fmt_f(100*m27['scaling_comparison']['v1_surface']['zipf']['hapax_ratio'], 2)}%</td>
      <td class="num">379 (58.8%)</td>
    </tr>
    <tr>
      <td><code>v5</code> Surface Wordforms (EXP27)</td>
      <td class="num">{v5_n}</td>
      <td class="num">{v5_tok:,}</td>
      <td class="num">{m27['scaling_comparison']['v5_surface']['heaps']['n_types']:,}</td>
      <td class="num">{fmt_f(m27['scaling_comparison']['v5_surface']['heaps']['beta'])}</td>
      <td class="num">{fmt_f(m27['scaling_comparison']['v5_surface']['zipf']['alpha'])}</td>
      <td class="num">{fmt_f(100*m27['scaling_comparison']['v5_surface']['zipf']['hapax_ratio'], 2)}%</td>
      <td class="num">432 (60.6%)</td>
    </tr>
    <tr>
      <td><code>v1</code> Lemmatized Stems (<code>MorphV2</code>)</td>
      <td class="num">{v1_n}</td>
      <td class="num">{v1_tok:,}</td>
      <td class="num">{m27['scaling_comparison']['v1_lemmatized_stems']['heaps']['n_types']:,}</td>
      <td class="num">{fmt_f(m27['scaling_comparison']['v1_lemmatized_stems']['heaps']['beta'])}</td>
      <td class="num">{fmt_f(m27['scaling_comparison']['v1_lemmatized_stems']['zipf']['alpha'])}</td>
      <td class="num">{fmt_f(100*m27['scaling_comparison']['v1_lemmatized_stems']['zipf']['hapax_ratio'], 2)}%</td>
      <td class="num">389 (72.5%)</td>
    </tr>
    <tr class="row-emph">
      <td><strong><code>v5</code> Lemmatized Stems (EXP27)</strong></td>
      <td class="num"><strong>{v5_n}</strong></td>
      <td class="num"><strong>{v5_tok:,}</strong></td>
      <td class="num"><strong>{m27['scaling_comparison']['v5_lemmatized_stems']['heaps']['n_types']:,}</strong></td>
      <td class="num"><strong>{fmt_f(m27['scaling_comparison']['v5_lemmatized_stems']['heaps']['beta'])}</strong></td>
      <td class="num"><strong>{fmt_f(m27['scaling_comparison']['v5_lemmatized_stems']['zipf']['alpha'])}</strong></td>
      <td class="num"><strong>{fmt_f(100*m27['scaling_comparison']['v5_lemmatized_stems']['zipf']['hapax_ratio'], 2)}%</strong></td>
      <td class="num"><strong>436 (+47; 73.7%)</strong></td>
    </tr>
  </tbody>
</table>

<div class="callout">
  <div class="callout-title">Key Epigraphic Scaling Insight (EXP05 &amp; EXP27)</div>
  Morphological lemmatization compresses Heaps' exponent from <code>&beta; = 0.814</code> to <code>0.729</code>, exposing a dense grammatical-lexical backbone (<code>73.7%</code> of all clean tokens stem from 436 recurring roots appearing &ge;3 times). Yet stem-level hapax remains ~<code>71%</code> even after corpus expansion because every newly excavated monument introduces novel personal names and local toponyms.
</div>

<figure>
  <img src="{plates[1]}" alt="Plate 1: Meroitic Script Primer and Morphological Anatomy" />
  <figcaption><strong>Fig. 1 (Plate 1).</strong> Official 23-sign Meroitic alphasyllabary rendered in Unicode (<em>Noto Sans Meroitic</em>, SIL OFL), blind unsupervised suffix boundary separation (<code>EXP01</code>: <code>AUC = 0.933 / 0.902</code>), and funerary vs. royal syntactic structure (<code>EXP02</code>: <code>89.85%</code> royal OOV rate).</figcaption>
</figure>

<!-- ═══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 2: MORPHOLOGY, SOV SYNTAX & PS- PREFIX                          -->
<!-- ═══════════════════════════════════════════════════════════════════════ -->
<h2>2. Unsupervised Agglutinative Morphology, SOV Syntax, and the Native <code>ps-</code> Prefix (EXP01, EXP02, EXP10, EXP12, EXP25)</h2>

<p>
  In <code>EXP01</code>, a fully unsupervised left/right branching-entropy and PPMI suffix-induction model was trained <strong>exclusively</strong> on <code>explore_train</code> (funerary epitaphs).
  Despite an extreme cross-genre lexical gap measured in <code>EXP02</code> — <strong>{fmt_f(oov_roy, 2)}%</strong> of royal-stela wordforms are completely unseen in funerary training data — the unsupervised model separated true <code>stem | suffix</code> boundaries blindly at
  <strong><code>ROC-AUC = {fmt_f(auc_fun, 4)}</code></strong> on <code>blind_test_funerary</code> and <strong><code>ROC-AUC = {fmt_f(auc_roy, 4)}</code></strong> on <code>blind_test_royal</code> (both <code>BH q = 0.0010</code>, 1,000 permutations).
  This demonstrates quantitatively that Meroitic's agglutinative suffix chain (<code>-l</code> determiner, <code>-leb</code> plural, <code>-s/-se</code> genitive, <code>-te</code> locative, <code>-ke</code> ablative/allative, <code>-wi/-lo</code> copula, <code>-b-he-te</code> verbal dative/imperative) is invariant across funerary and royal genres.
</p>

<p>
  Wave 2 (<code>EXP10</code>) implemented <code>MeroiticMorphV2</code>, adding verbal prefix stripping (<code>ps-</code>, <code>ye-</code>, <code>yi-</code>, <code>te-</code>, <code>p-</code>, <code>t-</code>, <code>m-</code>),
  consensus allographs, standalone colon-delimited grammatical enclitics crucial to classical cursive monuments like <code>REM 1044</code> (<code>l</code>, <code>lw</code>, <code>leb</code>, <code>se</code>, <code>te</code>, <code>wi</code>), and conservative two-part compound decomposition (e.g., <code>amnpte</code> &rarr; <em>Amun of Napata</em>, <code>qorelh</code> &rarr; <em>great king</em>).
  Crucially, negative-control stress testing on Basque, Finnish, and Swahili UD treebanks confirmed a false-positive anchoring rate of only <strong><code>0.0%–1.6%</code></strong>.
</p>

<p>
  Positional syntax audits (<code>EXP02</code>, <code>EXP12</code>) confirmed strict <strong>SOV (Subject–Object–Verb)</strong> clause-final predicate ordering (e.g., <code>abr ked · kdi are</code>, "he slew men, he seized women"; <code>q &le; 0.006</code>).
  Furthermore, Wave 4 (<code>EXP25</code>) uncovered an important morphophonological confounding factor: word-initial <code>ps-</code> (in recurring forms such as <code>psho</code>, <code>psoh</code>, <code>psih</code>, <code>psxrk</code>, <code>psixr</code>, <code>psoheb</code>) is predominantly the <strong>native Meroitic causative/benefactive verbal prefix</strong>, <em>not</em> the Egyptian masculine article <code>pꜣ-</code>.
  Filtering out <code>ps-</code> prior to Egyptian <code>/p/</code>-loanword screening (<code>EXP29</code>) and integrating explicit <code>ps-</code> parsing into Reader <code>v5</code> (<code>EXP31</code>) cleanly resolved <code>73</code> unknown verbal forms in <code>blind_test_funerary</code> as <code>Tier C: V.CAUS-[?]</code> without hallucinating root meanings.
</p>

<!-- ═══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 3: EGYPTIAN LOANWORD CALIBRATION                                -->
<!-- ═══════════════════════════════════════════════════════════════════════ -->
<h2>3. Phonological Calibration on Egyptian and Demotic Loanwords (EXP03)</h2>

<p>
  Historically attested Kushite–Egyptian contact provides an independent phonetic anchor. In <code>EXP03</code>, we learned a quantitative phonological correspondence map
  <em>Late Egyptian / Demotic &rarr; Meroitic</em> over 20 confirmed title, religious, and toponymic loanwords (including <code>pesto &larr; pꜣ-sꜣ-nsw</code> "viceroy", <code>pelmos &larr; pꜣ-mr-mšꜥ</code> "general", <code>wos &larr; ꜣst</code> "Isis", <code>asori &larr; wsjr</code> "Osiris", <code>amni &larr; jmn</code> "Amun", <code>at &larr; t</code> "bread", <code>ant &larr; ḥm-nṯr</code> "priest").
  Under strict Leave-One-Out (LOO) cross-validation, the calibrated transducer achieved <strong><code>ROC-AUC = {fmt_f(eg_auc, 4)}</code></strong>, <strong>Top-1 recall = 80.0%</strong>, and <strong>Top-3 recall = 90.0%</strong> (<code>p = 0.0010</code>).
</p>

<p>
  When screening unconfirmed candidates from TLA/KELLIA, we identified and corrected a classic multiple-comparison pitfall: testing a database's best-matching candidate against a single random draw from a control language inflates apparent passes (189/265).
  Replacing the naive null with a strict <strong>extreme-value <code>max-of-500</code> Basque + Finnish null</strong> reduced survival under <code>BH-FDR (q = 0.0051)</code> to exactly <strong>{eg_pass} of {eg_tot}</strong> recurring title/administrative candidates — notably <code>mlomrse &larr; mr-mšꜥ</code>, <code>temey &larr; tmy</code> ("town/district"), <code>mlekye &larr; mr-kꜣ.t</code> ("overseer of works"), and <code>tmne &larr; Tꜣ-mn</code>. All 14 remain quarantined as Tier B outside <code>strict_blind</code> mode.
</p>

<figure>
  <img src="{plates[2]}" alt="Plate 2: Blind NES Validation and Royal Stelae Frontier" />
  <figcaption><strong>Fig. 2 (Plate 2).</strong> Wave 1 synthesis: Egyptian loanword calibration (<code>EXP03</code>), initial blind NES/Nubian phylogenetic test (<code>EXP04</code>: Proto/Nile Nubian core <code>z = +2.61, q = 0.025</code> vs. null Basque and Finnish), and royal stelae frontier compression (<code>EXP05</code>).</figcaption>
</figure>

<!-- ═══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 4: RILLY VS. ROWAN PHYLOGENETIC SHOWDOWN                        -->
<!-- ═══════════════════════════════════════════════════════════════════════ -->
<h2 class="page-break">4. Resolving the Phylogenetic Debate: Rilly (NES) vs. Rowan (Afro-Asiatic) (EXP04, EXP08–09, EXP16, EXP18–19, EXP22)</h2>

<p>
  Two competing genetic classifications of Meroitic have dominated Nubian linguistics:
  <strong>Claude Rilly (2007, 2010, 2016)</strong> classifies Meroitic as an extinct branch of <strong>Northern East Sudanic (NES, Nilo-Saharan)</strong> alongside Nubian, Nara, Taman, and Nyimang;
  conversely, <strong>Kirsty Rowan (2006, 2011)</strong> demonstrated homorganic consonant co-occurrence restrictions (<em>Obligatory Contour Principle</em>, OCP) in Meroitic roots and argued for an <strong>Afro-Asiatic</strong> (Cushitic/Beja or Egyptian) affiliation.
  Our laboratory executed the first open, blind, 15-language computational showdown evaluating both claims simultaneously.
</p>

<h3>4.1. Blind Replication of Rowan's OCP Law and Native vs. Loanword Phonotactics (EXP22)</h3>
<p>
  Auditing adjacent consonant pairs across all three frozen splits in <code>EXP22</code> <strong>independently confirmed Rowan's empirical OCP observation</strong>:
  observed-to-expected (<code>O/E</code>) homorganic co-occurrence ratios were <strong><code>{fmt_f(ocp_tr)}</code></strong> (train), <strong><code>{fmt_f(ocp_fn)}</code></strong> (blind funerary; labial <code>LAB = 0.098</code>), and <strong><code>{fmt_f(ocp_ry)}</code></strong> (blind royal; dorsal <code>DOR = 0.159</code>) — all significant at <strong><code>BH q = 0.0010</code></strong>.
  Moreover, a purely phonotactic LOO classifier separates native NES roots from Egyptian loanwords at <strong><code>ROC-AUC = {fmt_f(phon_auc, 4)}</code> (<code>p = 0.0010</code>)</strong>: voiceless <code>/p/</code> occurs in <strong>40%</strong> of confirmed Egyptian loanwords vs. <strong>0%</strong> of native NES roots (consistent with the absence of <code>*p</code> in Proto-NES).
</p>

<h3>4.2. The 15-Language Blind Phylogenetic Showdown (EXP22)</h3>
<p>
  Using our position-weighted EM phonological transducer (<code>EXP16</code>) across the non-Egyptian core lexicon against <strong>15 comparative languages</strong> spanning NES (CND + ASJP), Afro-Asiatic (Coptic, Cushitic, Beja), and three negative controls (Basque, Finnish, Swahili),
  the result is decisive: <strong>ranks #1 through #6 are exclusively Nubian (Rilly's NES family)</strong>, with the top four clearing BH-FDR (<code>q &lt; 0.05</code>), whereas <strong>every Afro-Asiatic language fails</strong> and Cushitic <strong>Beja finishes dead last at #15 (<code>z = &minus;1.43, q = 0.922</code>)</strong>.
  Medieval Christian Old Nubian (<code>onw</code>) ranks lower (<code>#10, z = +0.93</code>) because Christianization in the 6th century CE introduced heavy Greek and Coptic lexical replacement, leaving modern Nubian branches (Dongolawi, Kenzi, Nobiin) and Proto-Nubian reconstructions closer to ancient Kushite basic vocabulary.
</p>

<div class="table-caption">Table 2. Complete 15-language blind phylogenetic ranking (EXP22; 1,000 permutations + BH-FDR).</div>
<table>
  <thead>
    <tr>
      <th class="num">#</th>
      <th>Comparative Language / Branch</th>
      <th>Hypothesis Group</th>
      <th class="num">N Concepts</th>
      <th class="num">z-Score</th>
      <th class="num">Perm. p</th>
      <th class="num">BH-FDR q</th>
      <th>Verdict</th>
    </tr>
  </thead>
  <tbody>
    {"".join(sd_rows_html)}
  </tbody>
</table>

<h3>4.3. Four-Channel Retrieval (EXP18) and Adjudication of 62 Contested Glosses (EXP19)</h3>
<p>
  Fusing four independent evidence channels (position-weighted EM phonology + POS compatibility + 5-branch Pan-Nubian triangulation + PPMI-SVD semantic fields) in <code>EXP18</code> boosted blind cognate retrieval <strong>Top-3 accuracy from 29.2% to {fmt_f(ch4_top3, 1)}%</strong> (<code>within-POS z = {ch4_z:+.2f}, BH q = {fmt_p(ch4_q)}</code>), while Basque (<code>25%</code>), Finnish (<code>46%</code>), and Swahili (<code>21%</code>) all remained null.
  In an independent multi-channel trial over 62 quarantined, scholarly contested entries (<code>EXP19</code>), <strong>{conf_n} of 26</strong> corpus-attested Rilly (2003) proposals passed multi-signal corroboration with zero contradictions — notably triple-channel corroborated <strong><code>mlo</code> ("good/worthy", <code>n=66, p=0.038</code>)</strong> and <strong><code>mte</code> ("child/page", <code>n=15, p=0.041</code>)</strong>.
</p>

<figure>
  <img src="{plates[5]}" alt="Plate 5: 15-Language Showdown, Rowan OCP, Clean Procrustes and WSD v4" />
  <figcaption><strong>Fig. 3 (Plate 5).</strong> Wave 4 synthesis (<code>EXP22</code>–<code>EXP25</code>): 15-language phylogenetic showdown (Top 6 = Nubian/NES, Beja #15), blind confirmation of Rowan's OCP law (<code>q = 0.001</code>), zero-augmentation Procrustes alignment to Egyptian AES (<code>AUC = 0.742, q = 0.006</code>), and 100% gold WSD accuracy (<code>EXP23</code>).</figcaption>
</figure>

<!-- ═══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 5: PROCRUSTES, NAPATAN ANNALS & BAYESIAN EM                     -->
<!-- ═══════════════════════════════════════════════════════════════════════ -->
<h2 class="page-break">5. Attacking Untranslated Royal Stelae: Procrustes AES, Napatan Annals, and Non-<code>ps-</code> Bayesian EM (EXP13, EXP24, EXP28–EXP30)</h2>

<p>
  To probe the untranslated lexical frontier of the long royal stelae (<code>REM 1003</code>, <code>REM 1044</code>, <code>REM 0094</code>), we deployed three independent cross-lingual and structural methodologies:
  (1) gap-safe PPMI-SVD embeddings aligned to Middle/Late Egyptian AES via <strong>LOO Orthogonal Procrustes</strong> (<code>EXP13</code>, <code>EXP24</code>, <code>EXP30</code>);
  (2) 6-motif narrative graph alignment against five public-domain Egyptian-language <strong>Napatan royal annals</strong> (Budge 1912: Piye, Tanwetamani, Aspelta, Harsiyotef, Nastasen; <code>EXP28</code>); and
  (3) regularized <strong>Bayesian EM with an IPA articulatory prior and 1-to-1 Optimal Transport</strong> after explicitly removing native <code>ps-</code> verbal prefixes (<code>EXP29</code>).
</p>

<div class="table-caption">Table 3. Quantitative outcomes across the three independent statistical gates of Waves 4–5 (EXP24, EXP28–EXP30).</div>
<table>
  <thead>
    <tr>
      <th>Experiment &amp; Method</th>
      <th>Target Channel</th>
      <th>Primary Metric</th>
      <th>Negative Controls / Permutation Null</th>
      <th>BH-FDR Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr class="row-emph">
      <td><strong>EXP24</strong> Procrustes (<code>v1</code>, 397 texts)</td>
      <td>Meroitic &rarr; Egyptian AES (LOO)</td>
      <td><strong>AUC = {fmt_f(proc_v1_auc, 4)}</strong>, Top-3 = 50.0%</td>
      <td>Basque 0.278 (<code>q=0.988</code>), Finnish <code>q=0.127</code></td>
      <td><span class="badge badge-solid">PASS (q={fmt_p(proc_v1_q)})</span></td>
    </tr>
    <tr>
      <td><strong>EXP30</strong> Procrustes (<code>v5</code>, 428 texts)</td>
      <td>Meroitic <code>v5</code> &rarr; Egyptian AES (LOO)</td>
      <td>AUC = {fmt_f(proc_v5_auc, 4)}, <code>p = {fmt_p(proc_v5_p)}</code></td>
      <td>Basque 0.284 (<code>p=0.98</code>), Finnish 0.527 (<code>p=0.31</code>)</td>
      <td><span class="badge badge-gray">BORDERLINE (q={fmt_p(proc_v5_q)})</span></td>
    </tr>
    <tr>
      <td><strong>EXP28</strong> Napatan Annals (8-block DTW)</td>
      <td>REM 1003 / 1044 / 0094 &harr; 5 annals</td>
      <td>Macro <code>cos = 0.77–0.95</code>; DTW max <code>z = +1.60</code></td>
      <td>1,000 block-order permutations (15 pairs)</td>
      <td><span class="badge badge-outline">0/15 PASS (q&ge;0.824)</span></td>
    </tr>
    <tr>
      <td><strong>EXP29-A</strong> Bayesian EM + 1-to-1 OT</td>
      <td>64 no-<code>/p/</code> stems &rarr; Pan-NES</td>
      <td>OT EM = &minus;0.9153 (beats Swahili <code>q=0.003</code>, Basque <code>q=0.020</code>)</td>
      <td><strong>Blocked by Finnish:</strong> <code>z=+0.33, q=0.372</code></td>
      <td><span class="badge badge-outline">GATE FAIL (0 words)</span></td>
    </tr>
    <tr>
      <td><strong>EXP29-B</strong> Bayesian EM (non-<code>ps-</code>)</td>
      <td>23 <code>/p/</code> stems &rarr; KELLIA Coptic/Eg</td>
      <td>OT EM = &minus;1.0953 (beats Swahili <code>q=0.003</code>)</td>
      <td>Basque <code>q=0.529</code>, Finnish <code>q=0.637</code></td>
      <td><span class="badge badge-outline">GATE FAIL (0 words)</span></td>
    </tr>
  </tbody>
</table>

<p>
  Together, <code>EXP28</code>–<code>EXP30</code> draw a razor-sharp boundary between macro-distributional signal and single-word decipherment.
  Clean zero-augmentation distributional geometry genuinely carries semantic structure: PPMI-SVD classifies <code>title</code> (<code>AUC = 0.905, q = 0.006</code>), <code>kinship</code> (<code>0.851, q = 0.006</code>), and <code>verb</code> (<code>0.779, q = 0.042</code>; <code>EXP13</code>), and Orthogonal Procrustes aligns cleanly to Egyptian AES (<code>AUC = 0.742, q = 0.006</code> on <code>v1</code>; <code>0.644, p = 0.020</code> on <code>v5</code>).
  Yet at the level of <em>individual unanchored unknown stems</em>:
  (a) short 2–3 consonant Meroitic skeletons collide by chance with Finnish CV/CVC skeletons in Bayesian EM (<code>EXP29</code>), and
  (b) Meroitic royal stelae weave cyclic campaign-and-booty loops rather than a single linear Napatan narrative arc (<code>EXP28</code>: macro thematic <code>cos = 0.77–0.95</code>, but <code>0/15</code> linear block DTW passes).
</p>

<div class="table-caption">Table 4. Three-way convergence matrix (EXP28 &times; EXP29 &times; EXP30) for 10 recurring unknown stems in REM 1003 and REM 1044.</div>
<table class="allow-break">
  <thead>
    <tr>
      <th>Stem</th>
      <th>EXP28: Napatan Zone</th>
      <th>EXP29: EM Pan-NES (Gate=FAIL)</th>
      <th>EXP30: Meroitic v5 NN</th>
      <th>EXP30: Projected Egyptian AES NN</th>
      <th>Honest Distributional Profile</th>
    </tr>
  </thead>
  <tbody>
    {"".join(conv_rows_html)}
  </tbody>
</table>

<figure>
  <img src="{plates[6]}" alt="Plate 6: Wave 5 Scaling, Napatan Parallels, Non-ps EM Gate and Complete REM 1003" />
  <figcaption><strong>Fig. 4 (Plate 6).</strong> Wave 5 synthesis (<code>EXP27</code>–<code>EXP32</code>): (A) Heaps scaling <code>v1 &rarr; v5</code>; (B) 3 royal stelae vs. 5 Budge (1912) Napatan annals (high macro cosine <code>0.77–0.95</code>, 0/15 linear DTW BH-FDR); (C) <code>EXP29</code> non-<code>ps-</code> EM negative-control gate and <code>EXP30</code> Procrustes <code>v5</code> audit; (D) 8-block resolution across all 490 words of <code>REM 1003</code> in Reader <code>v5</code> (<code>strict_blind, Tier B = 0</code>).</figcaption>
</figure>

<!-- ═══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 6: DETERMINISTIC READER V5 & COMPLETE ROYAL EDITIONS            -->
<!-- ═══════════════════════════════════════════════════════════════════════ -->
<h2 class="page-break">6. Deterministic Interlinear Reader <code>v5</code> and Complete Royal Stelae Editions (EXP06, EXP14, EXP20, EXP23, EXP31)</h2>

<p>
  All verified morphological, lexical, and syntactic layers are integrated into the deterministic CLI engine <code>src/meroitic_reader.py</code> (version <code>v5_ps_napatan</code>).
  Operating in <strong><code>strict_blind</code> mode (<code>Tier B = 0%</code>)</strong>, Reader <code>v5</code> combines:
  (1) the consensus <code>v3</code> lexicon (200 Layer A1 headwords + 105 Layer A2 confirmed variants/enclitics/onomasticon with zero unverified speculation);
  (2) contextual homograph disambiguation (<strong>WSD</strong>, <code>EXP23</code>: <code>15/15 = 100%</code> gold accuracy on <code>l</code>, <code>wi</code>, <code>at</code>, <code>to</code>, <code>ar</code>, never crossing <code>&#9633;</code> barriers);
  (3) zero-leakage syntactic onomastic frames for funerary inscriptions (<code>[PN: deceased / mother / father / kinsman]</code> and <code>[TOPONYM]-LOC</code>);
  (4) native causative/benefactive verbal prefix parsing (<strong><code>ps-</code> &rarr; <code>Tier C: V.CAUS-[?]</code></strong>); and
  (5) SOV clause segmentation with optional <code>EXP28</code> Napatan thematic zone headers (<code>--napatan-zones</code>) and untruncated full-inscription output (<code>--max-tokens 0</code>).
</p>

<div class="table-caption">Table 5. Final Reader <code>v5</code> strict-blind benchmarks (Tier B = 0%; EXP31).</div>
<table>
  <thead>
    <tr>
      <th>Benchmark / Royal Inscription (<code>strict_blind</code>, <code>Tier B = 0</code>)</th>
      <th class="num">Clean Tokens</th>
      <th class="num">SOV Clauses</th>
      <th class="num">Tier A (Confirmed)</th>
      <th class="num">Tier A+C (+Morph)</th>
      <th class="num"><code>ps-</code> Parsed</th>
      <th class="num">WSD</th>
    </tr>
  </thead>
  <tbody>
    <tr class="row-emph">
      <td><strong><code>blind_test_funerary</code></strong> (67 unseen epitaphs)</td>
      <td class="num">{r31_fun['n_non_lacuna_tokens']:,}</td>
      <td class="num">&mdash;</td>
      <td class="num"><strong>{fmt_f(r31_fun['tier_a_pct'], 2)}%</strong></td>
      <td class="num"><strong>{fmt_f(r31_fun['tier_ac_pct'], 2)}%</strong></td>
      <td class="num"><strong>{r31_fun['ps_verbal_prefix_parsed']}</strong></td>
      <td class="num">{r31_fun['contextual_wsd_tokens']}</td>
    </tr>
    <tr class="row-emph">
      <td><strong><code>REM 1003</code></strong> (Akinidad, complete FHN witness)</td>
      <td class="num"><strong>{r31_1003['n_non_lacuna_tokens']}</strong></td>
      <td class="num">{r31_1003['n_clauses']}</td>
      <td class="num"><strong>{fmt_f(r31_1003['tier_a_pct'], 2)}%</strong></td>
      <td class="num"><strong>{fmt_f(r31_1003['tier_ac_pct'], 2)}%</strong></td>
      <td class="num">{r31_1003['ps_verbal_prefix_parsed']}</td>
      <td class="num">{r31_1003['contextual_wsd_tokens']}</td>
    </tr>
    <tr>
      <td><strong><code>REM 0094</code></strong> (Kalabsha, complete FHN witness)</td>
      <td class="num"><strong>{r31_0094['n_non_lacuna_tokens']}</strong></td>
      <td class="num">{r31_0094['n_clauses']}</td>
      <td class="num"><strong>{fmt_f(r31_0094['tier_a_pct'], 2)}%</strong></td>
      <td class="num"><strong>{fmt_f(r31_0094['tier_ac_pct'], 2)}%</strong></td>
      <td class="num">{r31_0094['ps_verbal_prefix_parsed']}</td>
      <td class="num">{r31_0094['contextual_wsd_tokens']}</td>
    </tr>
    <tr>
      <td><strong><code>REM 1044</code></strong> (Taneyidamani, complete FHN corpus)</td>
      <td class="num"><strong>{r31_1044['n_non_lacuna_tokens']}</strong></td>
      <td class="num">{r31_1044['n_clauses']}</td>
      <td class="num"><strong>{fmt_f(r31_1044['tier_a_pct'], 2)}%</strong></td>
      <td class="num"><strong>{fmt_f(r31_1044['tier_ac_pct'], 2)}%</strong></td>
      <td class="num">{r31_1044['ps_verbal_prefix_parsed']}</td>
      <td class="num">{r31_1044['contextual_wsd_tokens']}</td>
    </tr>
  </tbody>
</table>

<h3>Sample Interlinear Outputs of Reader <code>v5</code> (Rendered in <em>Noto Sans Meroitic</em>)</h3>

<div class="specimen-box">
  <div class="specimen-mero">{clause1_mero}</div>
  <div class="specimen-tr">REM 1003 (Opening Royal Protocol, Block 1): amniren · qore · kdke · akinidd · pqr · peseto</div>
  <div class="specimen-en"><span class="badge badge-solid">Tier A 100%</span> <strong>SOV Reading:</strong> "Queen Amanirenas · King · Kandake · Prince Akinidad · prince (<em>pqr</em>) · Viceroy of Lower Nubia (<em>peseto &larr; Dem. pꜣ-sꜣ-nsw</em>)".</div>
</div>

<div class="specimen-box">
  <div class="specimen-mero">{clause2_mero}</div>
  <div class="specimen-tr">REM 1003 (Military Campaign Formula, Block 3): abr · ked · kdi · are</div>
  <div class="specimen-en"><span class="badge badge-solid">Tier A 100%</span> <strong>SOV Reading:</strong> "men (<em>abr</em>) · slew (<em>ked</em>) · women (<em>kdi</em>) · seized/took (<em>are</em>)".</div>
</div>

<div class="specimen-box">
  <div class="specimen-mero">{funerary_mero}</div>
  <div class="specimen-tr">Canonical Funerary Benediction: wos · asori · ato · mhe · ps-hr-ke-te</div>
  <div class="specimen-en"><span class="badge badge-solid">Tier A</span> + <span class="badge badge-gray">Tier C (ps-)</span> <strong>SOV Reading:</strong> "O Isis, O Osiris! abundant water (<em>ato mhe</em>) · cause-to-drink/give (<code>V.CAUS-hr-IMP</code>)".</div>
</div>

<figure>
  <img src="{plates[4]}" alt="Plate 4: Wave 3 EM Sound Laws, 4-Channel Retrieval, Conflict Trial and SOV Reading" />
  <figcaption><strong>Fig. 5 (Plate 4).</strong> Wave 3 breakthrough (<code>EXP16</code>–<code>EXP20</code>): position-weighted EM sound laws, 4-channel Pan-Nubian retrieval jumping from 29.2% to 75.0% Top-3 (<code>EXP18</code>), multi-signal adjudication of 62 contested glosses (<code>EXP19</code>), and strict-blind Reader progression.</figcaption>
</figure>

<!-- ═══════════════════════════════════════════════════════════════════════ -->
<!-- CHAPTER 7: FINAL VERDICT, EPISTEMIC WALL & EXPERIMENT MAP               -->
<!-- ═══════════════════════════════════════════════════════════════════════ -->
<h2 class="page-break">7. Final Scientific Verdict, Epistemic Frontier, and Complete Experiment Map</h2>

<div class="callout">
  <div class="callout-title">What Is Statistically Established vs. Where Mathematics Reaches Its Hard Wall</div>
  <p style="margin-bottom:4pt;">
    <strong>1. Permanently Verified Findings Passing Blind Holdouts &amp; BH-FDR (<code>q &lt; 0.05</code>):</strong>
    (i) Meroitic agglutinative morphology is reliably recoverable without supervision across genres (<code>AUC = 0.933 / 0.902</code>);
    (ii) Rilly's Northern East Sudanic classification decisively beats Afro-Asiatic hypotheses and negative controls across 15 languages (<code>#1–#6</code> Nubian, Dongolawi <code>z = +3.66, q = 0.0075</code>; Beja <code>#15, z = &minus;1.43</code>), while independently confirming Rowan's homorganic OCP constraint (<code>q = 0.001</code>) and native-vs-Egyptian phonotactic separation (<code>AUC = 0.840</code>);
    (iii) Egyptian/Demotic loanwords calibrate to <code>LOO AUC = 0.973</code> (14/71 candidates clearing extreme-value <code>max-of-500</code> nulls);
    (iv) zero-augmentation Orthogonal Procrustes aligns Meroitic distributional geometry to Egyptian AES (<code>AUC = 0.742, q = 0.006</code>);
    (v) Reader <code>v5</code> resolves <code>82.2%</code> of unseen funerary tokens and <code>77.8%</code> of the complete 490-word <code>REM 1003</code> stela in <code>strict_blind</code> mode with <code>0%</code> hallucinated glosses.
  </p>
  <p style="margin-bottom:0;">
    <strong>2. The Hard Epistemic Wall (<code>0</code> Newly Proven Royal Words Beyond Global Gates):</strong>
    Neither corpus expansion (<code>+14.7%</code>), nor parallel Napatan Egyptian annals (<code>0/15</code> DTW BH-FDR), nor non-<code>ps-</code> Bayesian EM + 1-to-1 Optimal Transport proved a single new unanchored word in <code>REM 1003</code>, <code>REM 1044</code>, or <code>REM 0094</code>.
    This ceiling is <strong>information-theoretic, not algorithmic</strong>: with 2–3 consonant skeletons, ~71% onomastic stem hapax, and fewer than twenty long royal narratives, random phonetic collisions with simple-phonotactic controls (such as Finnish) overwhelm unanchored cognate search.
    Breaking this wall requires external archaeological evidence — either a royal Meroitic–Egyptian/Greek bilingual stela or a multi-fold expansion of digitized royal narrative corpora.
  </p>
</div>

<div class="table-caption">Table 6. Master summary of all five experimental waves (EXP00–EXP32; reproducible via <code>python run_all.py</code>).</div>
<table>
  <thead>
    <tr>
      <th>Wave</th>
      <th>Scope</th>
      <th>Core Methodology</th>
      <th>Headline Verified Outcome</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Wave 1</strong></td>
      <td><code>EXP00–07</code></td>
      <td>Zero-augmentation corpus, frozen splits, morphology, Egyptian calibration, blind NES, Reader <code>v1</code>, Plates 1–2</td>
      <td>397 texts / 7,068 tok. (rejected 98% augmentation); morphology <code>AUC=0.933/0.902</code>; Egyptian <code>AUC=0.973</code> (14/71); Proto-Nubian <code>z=+2.61, q=0.025</code></td>
    </tr>
    <tr>
      <td><strong>Wave 2</strong></td>
      <td><code>EXP08–15</code></td>
      <td>Proto-NES sound laws, Pan-NES, <code>MorphV2</code>, POS+NES, royal architecture, PPMI-SVD, Plate 3</td>
      <td><code>MorphV2</code> (<code>0–1.6%</code> FP on controls); PPMI-SVD classifies titles (<code>0.905</code>), kinship (<code>0.851</code>), verbs (<code>0.779</code>)</td>
    </tr>
    <tr>
      <td><strong>Wave 3</strong></td>
      <td><code>EXP16–21</code></td>
      <td>Position-weighted EM, multi-witness FHN corpus, 4-channel retrieval, 62-word conflict trial, SOV <code>v3</code>, Plate 4</td>
      <td>4-channel Top-3 = <strong>75.0%</strong> (<code>q=0.016</code>); <code>11/26</code> contested entries corroborated (<code>mlo</code>, <code>mte</code>); full FHN <code>REM 1003</code> (490w) &amp; <code>REM 0094</code> (234w)</td>
    </tr>
    <tr>
      <td><strong>Wave 4</strong></td>
      <td><code>EXP22–26</code></td>
      <td>Rilly vs. Rowan showdown (OCP + 15 languages), WSD, clean Procrustes AES, KELLIA screen, Plate 5</td>
      <td>Rowan OCP confirmed (<code>q=0.001</code>) + Rilly NES <code>#1–#6</code> (Dongolawi <code>z=+3.66</code>, Beja <code>#15</code>); WSD <code>15/15</code>; Procrustes <code>AUC=0.742, q=0.006</code>; native <code>ps-</code> prefix</td>
    </tr>
    <tr class="row-emph">
      <td><strong>Wave 5</strong></td>
      <td><code>EXP27–32</code></td>
      <td>Scaling <code>v5</code>, Napatan annals (Budge 1912), non-<code>ps-</code> EM, Procrustes <code>v5</code>, full editions <code>v5</code>, Plate 6</td>
      <td>428 texts / 8,110 tok. (+14.7%, 0 leakage); Napatan macro <code>cos=0.77–0.95</code> (0/15 DTW); EM gate <code>FAIL</code> (0 hallucinations); Reader <code>v5</code> (<code>82.2%</code> funerary, full <code>REM 1003</code> 490w &amp; <code>REM 0094</code> 234w); <strong>31/31 tests OK</strong></td>
    </tr>
  </tbody>
</table>

<h3>Reproducibility, Key References, and Open Licenses</h3>
<ul style="font-size: 8.3pt; line-height: 1.42;">
  <li><strong>Primary Scholarly Literature:</strong> F. Ll. Griffith (1911–1925), <em>Karanòg / Meroitic Inscriptions</em>; F. Hintze (1960), <em>Studien zur meroitischen Chronologie</em>; E. A. W. Budge (1912), <em>Annals of Nubian Kings</em> (Public Domain, Archive.org); T. Eide et al. (1994–2000), <em>Fontes Historiae Nubiorum (FHN I–III)</em>; K. Rowan (2006, 2011), <em>Meroitic — A Phonological Investigation</em>; C. Rilly (2010), <em>Le méroïtique et sa famille linguistique</em>; C. Rilly &amp; A. de Voogt (2012), <em>The Meroitic Language and Writing System</em>; J. Luo &amp; R. Barzilay (2021), TACL; J. Otten &amp; A. Anastasopoulos (2025), ACL ALP Workshop.</li>
  <li><strong>Open Datasets &amp; Attribution (full provenance in <code>NOTICE</code>):</strong> Griffith/Kovetsky epigraphic corpus (CC BY 4.0) &amp; deduplicated Millet/Gebel Adda supplement; <em>Comparative Nubian Dictionary</em> <code>cnd-data</code> (Apache 2.0); Lexibank/ASJP CLDF NES &amp; Afro-Asiatic wordlists (CC BY 4.0); KELLIA Coptic Lexicon v1.2, TLA Egyptian/Demotic etymologies &amp; AES Middle/Late Egyptian (CC BY-SA 4.0); Universal Dependencies: Basque BDT (CC BY-NC-SA 3.0), Finnish TDT &amp; Swahili (CC BY-SA 4.0); <em>Noto Sans Meroitic</em> font (SIL OFL 1.1).</li>
  <li><strong>Deterministic Reproduction:</strong> <code>python run_all.py</code> (33 experiments, <code>seed=20261215</code>), <code>python -m compileall -q -f src experiments tests run_all.py</code> (exit 0), <code>python -m unittest discover -s tests -v</code> (<code>31/31 OK</code>), verified by <code>MANIFEST.sha256</code>.</li>
</ul>

</body>
</html>
"""


def main() -> None:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    html_path = SCRATCH_DIR / "meroitic_monograph_en_mono.html"
    html_path.write_text(build_html(), encoding="utf-8")

    browser = CHROME_EXE if CHROME_EXE.exists() else EDGE_EXE
    if not browser.exists():
        raise FileNotFoundError("Neither Chrome nor Edge found for PDF rendering.")

    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--allow-file-access-from-files",
        f"--print-to-pdf={OUT_PDF}",
        "--no-pdf-header-footer",
        html_path.resolve().as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    if not OUT_PDF.exists() or OUT_PDF.stat().st_size < 10000:
        raise RuntimeError(f"PDF generation failed: {proc.stderr}")

    import pymupdf
    prev_dir = SCRATCH_DIR / "pdf_preview"
    prev_dir.mkdir(parents=True, exist_ok=True)
    for old in prev_dir.glob("page_*.png"):
        old.unlink()
    doc = pymupdf.open(str(OUT_PDF))
    n_pages = len(doc)
    for idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=150)
        pix.save(str(prev_dir / f"page_{idx:02d}.png"))
    doc.close()

    print(f"English Monochrome Academic PDF generated: {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes, {n_pages} pages)")


if __name__ == "__main__":
    main()
