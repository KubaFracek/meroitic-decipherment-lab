"""Deterministic one-command runner for meroitic-decipherment-lab (EXP00-EXP32: Waves 1-5)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

EXPERIMENTS = [
    # Wave 1
    "experiments/exp00_corpus_audit_and_splits/run.py",
    "experiments/exp01_morphology_and_suffix_segmentation/run.py",
    "experiments/exp02_formula_and_syntax_structure/run.py",
    "experiments/exp03_egyptian_loanword_calibration/run.py",
    "experiments/exp04_nes_old_nubian_blind_test/run.py",
    "experiments/exp05_royal_stelae_frontier/run.py",
    "experiments/exp06_meroitic_interlinear_reader/run.py",
    "experiments/exp07_visual_plates_and_monograph/run.py",
    # Wave 2
    "experiments/exp08_proto_nes_sound_law_transducer/run.py",
    "experiments/exp09_pan_nes_multibranch_triangulation/run.py",
    "experiments/exp10_prefix_compound_allograph_parser/run.py",
    "experiments/exp11_pos_constrained_joint_decipherment/run.py",
    "experiments/exp12_royal_narrative_architecture/run.py",
    "experiments/exp13_ppmi_svd_semantic_propagation/run.py",
    "experiments/exp14_reader_v2_and_royal_editions/run.py",
    "experiments/exp15_wave2_plate_and_report/run.py",
    # Wave 3
    "experiments/exp16_em_position_weighted_nes/run.py",
    "experiments/exp17_lexicon_v3_onomasticon_and_witnesses/run.py",
    "experiments/exp18_four_channel_joint_decipherment/run.py",
    "experiments/exp19_scholarly_conflict_trial/run.py",
    "experiments/exp20_reader_v3_and_sov_translator/run.py",
    "experiments/exp21_wave3_plate_and_monograph/run.py",
    # Wave 4
    "experiments/exp22_rowan_ocp_and_14lang_showdown/run.py",
    "experiments/exp23_contextual_wsd_and_3witness_rem1003/run.py",
    "experiments/exp24_clean_procrustes_alignment_audit/run.py",
    "experiments/exp25_kellia_coptic_and_pan_nes_1to1_screen/run.py",
    "experiments/exp26_plate5_and_final_ceiling/run.py",
    # Wave 5
    "experiments/exp27_open_epigraphic_scaling_v5/run.py",
    "experiments/exp28_napatan_royal_annals_parallel_alignment/run.py",
    "experiments/exp29_bayesian_em_cognate_decipherment_non_ps/run.py",
    "experiments/exp30_deep_contextual_procrustes_propagation/run.py",
    "experiments/exp31_reader_v5_and_complete_rem1003_edition/run.py",
    "experiments/exp32_plate6_and_synthesis/run.py",
]


def main() -> int:
    t0 = time.perf_counter()
    for rel in EXPERIMENTS:
        script = ROOT / rel
        print(f"\n=== Running {rel} ===", flush=True)
        ts = time.perf_counter()
        res = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
        if res.returncode != 0:
            print(f"FAILED: {rel} (exit {res.returncode})", file=sys.stderr)
            return res.returncode
        print(f"--- Finished {rel} in {time.perf_counter() - ts:.2f}s ---", flush=True)
    print(f"\nAll 33 experiments (EXP00-EXP32) completed in {time.perf_counter() - t0:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
