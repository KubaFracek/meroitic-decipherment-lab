"""Unit tests for meroitic-decipherment-lab (Iron Rules 1-5 verification).

Tests:
  1. Meroitic Unicode (U+10980-U+109FF) encoding & cursive round-trip fidelity.
  2. Strict lacuna-barrier (`□`) isolation: zero bigrams or windows ever cross `□`.
  3. Zero-leakage frozen splits (`splits.json`): pairwise disjoint inscription IDs,
     zero cemetery overlap between `explore_train` and `blind_test_funerary`, and
     strict inclusion of `REM 1003`, `REM 1044`, `REM 0094` in `blind_test_royal`.
  4. Zero synthetic augmentation / duplicate inscription IDs in `meroitic_corpus.json`.
  5. Statistical primitives (`bh_fdr`, `roc_auc_score`, `perm_pvalue`).
  6. Deterministic interlinear reader (`src/meroitic_reader.py`) & `strict_blind` quarantine.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meroitic_reader import MeroiticInterlinearReader
from src.meroitic_script import (
    LACUNA_BARRIER,
    MEROITIC_SIGNS,
    from_unicode_cursive,
    iter_clean_segments,
    iter_safe_bigrams,
    iter_safe_windows,
    split_into_signs,
    to_unicode_cursive,
    to_unicode_hieroglyphs,
    tokenize_with_barriers,
)
from src.stats_utils import bh_fdr, perm_pvalue, roc_auc_score


class TestMeroiticScriptAndBarriers(unittest.TestCase):
    def test_23_official_signs_unicode_blocks(self) -> None:
        self.assertEqual(len(MEROITIC_SIGNS), 23)
        for s in MEROITIC_SIGNS:
            self.assertTrue(0x109A0 <= s.cursive_cp <= 0x109B7)
            self.assertTrue(0x10980 <= s.hieroglyph_cp <= 0x1099D)

    def test_cursive_unicode_round_trip(self) -> None:
        phrase = "wos asori qore kdke ato mhe pesto pelmos"
        uni = to_unicode_cursive(phrase)
        self.assertTrue(all(0x109A0 <= ord(c) <= 0x109B7 for c in uni if c not in (" ", "\u205d")))
        self.assertEqual(from_unicode_cursive(uni), phrase)
        hiero = to_unicode_hieroglyphs("qore")
        self.assertEqual(len(hiero), 4)

    def test_lacuna_barrier_blocks_bigrams_and_windows(self) -> None:
        tokens = tokenize_with_barriers("wos asori [...] ato mhe .. pshrkete", convention="fhn")
        self.assertIn(LACUNA_BARRIER, tokens)
        segs = iter_clean_segments(tokens)
        self.assertEqual(segs, [["wos", "asori"], ["ato", "mhe"], ["pshrkete"]])
        bigrams = list(iter_safe_bigrams(tokens))
        self.assertEqual(bigrams, [("wos", "asori"), ("ato", "mhe")])
        # Verify NO cross-gap pair ('asori', 'ato') or ('mhe', 'pshrkete') exists!
        self.assertNotIn(("asori", "ato"), bigrams)
        self.assertNotIn(("mhe", "pshrkete"), bigrams)
        windows = list(iter_safe_windows(tokens, window=2))
        self.assertNotIn(("asori", "ato"), windows)
        self.assertNotIn(("wos", "ato"), windows)

    def test_inline_damage_splits_around_barrier(self) -> None:
        tokens = tokenize_with_barriers("wES a..tE mXe", convention="millet")
        self.assertEqual(tokens, ["wos", "a", LACUNA_BARRIER, "to", "mhe"])
        bigrams = list(iter_safe_bigrams(tokens))
        self.assertNotIn(("a", "to"), bigrams)


class TestZeroLeakageCorpusAndSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = json.loads((ROOT / "data" / "processed" / "meroitic_corpus.json").read_text(encoding="utf-8"))
        cls.splits = json.loads((ROOT / "data" / "processed" / "splits.json").read_text(encoding="utf-8"))
        cls.by_id = {ins["id"]: ins for ins in cls.corpus["inscriptions"]}

    def test_zero_duplicate_inscriptions(self) -> None:
        ids = [ins["id"] for ins in self.corpus["inscriptions"]]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate inscription IDs detected!")
        self.assertGreaterEqual(len(ids), 390)

    def test_frozen_splits_strictly_disjoint(self) -> None:
        s_tr = set(self.splits["explore_train"])
        s_fn = set(self.splits["blind_test_funerary"])
        s_ry = set(self.splits["blind_test_royal"])
        self.assertEqual(s_tr & s_fn, set())
        self.assertEqual(s_tr & s_ry, set())
        self.assertEqual(s_fn & s_ry, set())
        self.assertEqual(s_tr | s_fn | s_ry, set(self.by_id.keys()))
        self.assertEqual(self.splits["seed"], 20261215)

    def test_target_royal_stelae_strictly_in_blind_royal(self) -> None:
        s_ry = set(self.splits["blind_test_royal"])
        for rid in ("REM 1003", "REM 1044", "REM 0094"):
            self.assertIn(rid, s_ry)
            self.assertGreater(self.by_id[rid]["n_clean_tokens"], 200)

    def test_zero_funerary_cemetery_leakage(self) -> None:
        tr_sites = {self.by_id[i]["site_group"] for i in self.splits["explore_train"] if self.by_id[i]["genre"] == "funerary"}
        fn_sites = {self.by_id[i]["site_group"] for i in self.splits["blind_test_funerary"]}
        self.assertEqual(tr_sites & fn_sites, set(), f"Funerary cemetery overlap: {tr_sites & fn_sites}")


class TestStatsAndInterlinearReader(unittest.TestCase):
    def test_stats_utilities(self) -> None:
        self.assertAlmostEqual(roc_auc_score([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertAlmostEqual(roc_auc_score([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]), 0.5)
        qs = bh_fdr([0.001, 0.04, 0.5])
        self.assertLess(qs[0], 0.05)
        self.assertGreater(qs[2], 0.05)
        self.assertAlmostEqual(perm_pvalue(1.0, [0.1, 0.2, 0.3], alternative="greater"), 0.25)

    def test_reader_strict_blind_quarantine_and_lacuna(self) -> None:
        reader_blind = MeroiticInterlinearReader(strict_blind=True)
        self.assertEqual(len(reader_blind.tier_b_candidates), 0)
        res = reader_blind.analyze_tokens(["wos", LACUNA_BARRIER, "qoreli", "mlomrse", "zxqkv"])
        by_tok = {t["token_canonical"]: t for t in res["tokens"]}
        self.assertEqual(by_tok["wos"]["tier"], "Tier A")
        self.assertEqual(by_tok[LACUNA_BARRIER]["tier"], "Tier D")
        self.assertEqual(by_tok[LACUNA_BARRIER]["gloss"], "[LACUNA]")
        self.assertEqual(by_tok["qoreli"]["tier"], "Tier A")
        self.assertIn("DET", by_tok["qoreli"]["gloss"])
        # Zero Tier B permitted in strict_blind
        self.assertEqual(res["tier_counts"].get("Tier B", 0), 0)

    def test_reader_determinism_and_cli(self) -> None:
        r1 = MeroiticInterlinearReader(strict_blind=True).analyze_tokens(["qore", "kdke", "ato", "mhe"])
        r2 = MeroiticInterlinearReader(strict_blind=True).analyze_tokens(["qore", "kdke", "ato", "mhe"])
        self.assertEqual(r1, r2)
        proc = subprocess.run(
            [sys.executable, "-m", "src.meroitic_reader", "--rem", "REM 1003", "--max-tokens", "10", "--strict-blind", "--format", "json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["n_tokens_analyzed"], 10)
        self.assertTrue(payload["strict_blind"])


class TestWave2BreakthroughModules(unittest.TestCase):
    def test_nes_sound_law_transducer_orthography(self) -> None:
        from src.nes_transducer import expand_meroitic_orthography, transduced_similarity
        self.assertEqual(expand_meroitic_orthography("kdi"), "kadi")
        self.assertEqual(expand_meroitic_orthography("mlo"), "malo")
        # Nasal invisibility + sound-law transducer must score ktke ~ kandake high
        s_raw = transduced_similarity("ktke", "kandake", mode="raw")
        s_law = transduced_similarity("ktke", "kandake", mode="full_sound_laws")
        self.assertGreater(s_law, s_raw)
        self.assertGreater(s_law, 0.75)

    def test_morph_v2_prefix_compound_enclitic_and_low_fp(self) -> None:
        reader = MeroiticInterlinearReader(strict_blind=True)
        # Prefixed verb ye-ked-i (REM 1003), compound qorelh (REM 0094), enclitic lw (REM 1044), Amun of Napata amnpte
        res = reader.analyze_tokens(["yekedi", "qorelh", "lw", "amnpte", "kdweli", "armeyoseli"])
        by_t = {t["token_canonical"]: t for t in res["tokens"]}
        self.assertEqual(by_t["yekedi"]["tier"], "Tier A")
        self.assertIn("kill", by_t["yekedi"]["gloss"])
        self.assertEqual(by_t["qorelh"]["tier"], "Tier A")
        self.assertIn("great", by_t["qorelh"]["gloss"])
        self.assertEqual(by_t["lw"]["tier"], "Tier A")
        self.assertEqual(by_t["amnpte"]["tier"], "Tier A")
        self.assertIn("Napata", by_t["amnpte"]["gloss"])
        self.assertEqual(by_t["kdweli"]["tier"], "Tier A")
        self.assertEqual(by_t["armeyoseli"]["tier"], "Tier A")
        self.assertIn("Rome", by_t["armeyoseli"]["gloss"])

    def test_exp08_exp10_exp13_metrics_integrity(self) -> None:
        exp08 = json.loads((ROOT / "experiments" / "exp08_proto_nes_sound_law_transducer" / "metrics.json").read_text(encoding="utf-8"))
        # Proto/Nile Nubian must pass BH-FDR while all 3 negative controls stay null
        laws = exp08["core_lexicon_ablation"]["full_sound_laws"]
        self.assertTrue(laws["proto_nile_nubian_cnd"]["passes_bh_fdr_005"])
        self.assertFalse(laws["control_basque"]["passes_bh_fdr_005"])
        self.assertFalse(laws["control_finnish"]["passes_bh_fdr_005"])
        self.assertFalse(laws["control_swahili"]["passes_bh_fdr_005"])
        exp10 = json.loads((ROOT / "experiments" / "exp10_prefix_compound_allograph_parser" / "metrics.json").read_text(encoding="utf-8"))
        self.assertLess(exp10["false_positive_negative_controls"]["basque_ud"]["false_positive_anchor_rate"], 0.05)
        self.assertLess(exp10["false_positive_negative_controls"]["finnish_ud"]["false_positive_anchor_rate"], 0.05)
        exp13 = json.loads((ROOT / "experiments" / "exp13_ppmi_svd_semantic_propagation" / "metrics.json").read_text(encoding="utf-8"))
        self.assertGreater(exp13["per_semantic_field_loo"]["title"]["loo_roc_auc"], 0.80)


class TestWave3BreakthroughModules(unittest.TestCase):
    def test_exp16_em_position_weighted_beats_all_3_controls(self) -> None:
        exp16 = json.loads((ROOT / "experiments" / "exp16_em_position_weighted_nes" / "metrics.json").read_text(encoding="utf-8"))
        ev = exp16["loo_evaluation"]
        self.assertTrue(ev["proto_nile_nubian_cnd"]["passes_bh_fdr_005"])
        self.assertTrue(ev["dongolawi_dgl"]["passes_bh_fdr_005"])
        self.assertGreater(ev["proto_nile_nubian_cnd"]["z_score"], 3.0)
        self.assertFalse(ev["control_basque"]["passes_bh_fdr_005"])
        self.assertFalse(ev["control_finnish"]["passes_bh_fdr_005"])
        self.assertFalse(ev["control_swahili"]["passes_bh_fdr_005"])

    def test_exp18_4channel_within_pos_beats_all_3_controls(self) -> None:
        exp18 = json.loads((ROOT / "experiments" / "exp18_four_channel_joint_decipherment" / "metrics.json").read_text(encoding="utf-8"))
        pa = exp18["part_a_core_4channel_benchmark"]
        self.assertTrue(pa["pan_nubian_5branch"]["passes_within_pos_bh_fdr"])
        self.assertGreaterEqual(pa["pan_nubian_5branch"]["4ch_top3"], 0.70)
        self.assertFalse(pa["control_basque"]["passes_within_pos_bh_fdr"])
        self.assertFalse(pa["control_finnish"]["passes_within_pos_bh_fdr"])
        self.assertFalse(pa["control_swahili"]["passes_within_pos_bh_fdr"])

    def test_exp19_conflict_trial_corroborates_mlo_and_mte(self) -> None:
        exp19 = json.loads((ROOT / "experiments" / "exp19_scholarly_conflict_trial" / "metrics.json").read_text(encoding="utf-8"))
        corrob_hws = {d["headword"] for d in exp19["corroborated_multi_signal"]}
        self.assertIn("mlo", corrob_hws)
        self.assertIn("mte", corrob_hws)
        self.assertGreaterEqual(len(corrob_hws), 10)

    def test_reader_v3_syntactic_onomasticon_and_lacuna_isolation(self) -> None:
        reader = MeroiticInterlinearReader(strict_blind=True, use_v3_lexicon=True)
        # Syntactic frame must detect mother before tedxel, father before terikel, and NEVER cross □!
        res = reader.analyze_tokens(["wos", "asori", "malotoni", "xakemye", "tedxel", LACUNA_BARRIER, "zorkye", "terikel"], include_clauses=True)
        by_t = {t["token_canonical"]: t for t in res["tokens"]}
        self.assertIn("PN: deceased", by_t["malotoni"]["gloss"])
        self.assertIn("PN: mother", by_t["xakemye"]["gloss"])
        self.assertIn("PN: father", by_t["zorkye"]["gloss"])
        self.assertEqual(res["tier_counts"].get("Tier B", 0), 0)
        self.assertGreaterEqual(len(res["sov_clauses"]), 2)

    def test_reader_v3_cli_translate_and_fhn_witness(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "src.meroitic_reader", "--rem", "REM 1003", "--witness", "fhn", "--max-tokens", "15", "--strict-blind", "--translate", "--format", "json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["reader_version"], "v5_ps_napatan")
        self.assertTrue(payload["strict_blind"])
        self.assertGreaterEqual(len(payload["sov_clauses"]), 1)


class TestWave4UltimateCeilingModules(unittest.TestCase):
    def test_exp22_rowan_ocp_and_15lang_showdown(self) -> None:
        exp22 = json.loads((ROOT / "experiments" / "exp22_rowan_ocp_and_14lang_showdown" / "metrics.json").read_text(encoding="utf-8"))
        # Rowan OCP must replicate blindly across all 3 splits
        for sp in ("explore_train", "blind_test_funerary", "blind_test_royal"):
            self.assertTrue(exp22["rowan_ocp_audit"][sp]["ocp_significant_005"])
            self.assertLess(exp22["rowan_ocp_audit"][sp]["oe_homorganic_ratio"], 0.75)
        # Native vs Egyptian loanword phonotactic classifier must exceed 0.80 AUC
        self.assertGreater(exp22["native_vs_egyptian_phonotactic_classifier"]["loo_roc_auc"], 0.80)
        # Top 4 in 15-language showdown must all be Rilly NES passing BH-FDR; Afro-Asiatic & Controls null
        sd = exp22["showdown_14_languages"]
        for top_row in sd[:4]:
            self.assertEqual(top_row["family_group"], "Rilly NES")
            self.assertTrue(top_row["passes_bh_fdr_005"])
        for row in sd:
            if row["family_group"] in ("Rowan Afro-Asiatic", "Negative Control"):
                self.assertFalse(row["passes_bh_fdr_005"])

    def test_exp23_contextual_wsd_in_reader_v4(self) -> None:
        reader = MeroiticInterlinearReader(strict_blind=True, use_v3_lexicon=True)
        # `l` after qore -> DET; `l` after 5000 -> give (V); `wi` after qoreli -> COP; `at` before amni -> priest
        res = reader.analyze_tokens(["qore", "l", "5000", "l", "qoreli", "wi", "at", "amni", "at", "mhe"])
        toks = res["tokens"]
        self.assertEqual(toks[1]["gloss"], "DET")
        self.assertEqual(toks[3]["gloss"], "give (V)")
        self.assertEqual(toks[5]["gloss"], "COP")
        self.assertIn("priest", toks[6]["gloss"])
        self.assertEqual(toks[8]["gloss"], "bread")

    def test_exp24_clean_procrustes_egyptian_beats_controls(self) -> None:
        exp24 = json.loads((ROOT / "experiments" / "exp24_clean_procrustes_alignment_audit" / "metrics.json").read_text(encoding="utf-8"))
        self.assertTrue(exp24["meroitic_to_egyptian_aes"]["passes_bh_fdr_005"])
        self.assertGreater(exp24["meroitic_to_egyptian_aes"]["loo_roc_auc"], 0.70)
        self.assertFalse(exp24["meroitic_to_basque_control"]["passes_bh_fdr_005"])
        self.assertFalse(exp24["meroitic_to_finnish_control"]["passes_bh_fdr_005"])

    def test_exp25_kellia_negative_control_honesty(self) -> None:
        exp25 = json.loads((ROOT / "experiments" / "exp25_kellia_coptic_and_pan_nes_1to1_screen" / "metrics.json").read_text(encoding="utf-8"))
        self.assertGreater(exp25["kellia_total_etymologies_parsed"], 1000)
        self.assertFalse(exp25["global_negative_control_gate_passed"])


class TestWave5ExternalDataAndNapatanModules(unittest.TestCase):
    def test_exp27_scaled_corpus_zero_blind_leakage(self) -> None:
        exp27 = json.loads((ROOT / "experiments" / "exp27_open_epigraphic_scaling_v5" / "metrics.json").read_text(encoding="utf-8"))
        self.assertGreater(exp27["v5_inscriptions"], exp27["v1_inscriptions"])
        self.assertGreater(exp27["v5_clean_tokens"], 8000)
        self.assertTrue(exp27["zero_blind_leakage_verified"])
        # Verify frozen splits.json was NEVER mutated (still 312 / 67 / 18)
        splits = json.loads((ROOT / "data" / "processed" / "splits.json").read_text(encoding="utf-8"))
        self.assertEqual(len(splits["explore_train"]), 312)
        self.assertEqual(len(splits["blind_test_funerary"]), 67)
        self.assertEqual(len(splits["blind_test_royal"]), 18)

    def test_exp28_napatan_annals_extraction_and_honest_bh_fdr(self) -> None:
        exp28 = json.loads((ROOT / "experiments" / "exp28_napatan_royal_annals_parallel_alignment" / "metrics.json").read_text(encoding="utf-8"))
        annals = exp28["napatan_annals_extracted"]
        self.assertGreaterEqual(len(annals), 5)
        for name, wc in annals.items():
            self.assertGreater(wc, 2000, f"Napatan annal {name} too short")
        # High macro genre cosine (> 0.75) across all 3 royal stelae
        for rid in ("REM 1003", "REM 1044", "REM 0094"):
            self.assertGreater(exp28["best_napatan_match_per_stela"][rid]["macro_genre_cosine"], 0.75)
            # Honest BH-FDR check: linear 8-block DTW does not falsely claim significance
            self.assertFalse(exp28["best_napatan_match_per_stela"][rid]["passes_bh_fdr_005"])

    def test_exp29_bayesian_em_non_ps_separation_and_control_gate(self) -> None:
        exp29 = json.loads((ROOT / "experiments" / "exp29_bayesian_em_cognate_decipherment_non_ps" / "metrics.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(exp29["ps_prefix_stems_excluded_count"], 10)
        # Branch A beats Basque & Swahili but fails global gate due to Finnish -> honest 0 validated
        ba = exp29["branch_a_native_nes"]
        self.assertTrue(ba["controls"]["Basque_UD"]["target_beats_control_005"])
        self.assertTrue(ba["controls"]["Swahili_UD"]["target_beats_control_005"])
        self.assertFalse(ba["passes_global_negative_control_gate"])
        self.assertEqual(ba["n_validated_tier_b"], 0)
        self.assertEqual(exp29["branch_b_non_ps_kellia"]["n_validated_tier_b"], 0)

    def test_exp30_procrustes_v5_and_full_10stem_convergence(self) -> None:
        exp30 = json.loads((ROOT / "experiments" / "exp30_deep_contextual_procrustes_propagation" / "metrics.json").read_text(encoding="utf-8"))
        # Meroitic v5 -> Egyptian AES beats Basque & Finnish AUC (nominal p < 0.05)
        self.assertGreater(exp30["procrustes_v5_to_egyptian_aes"]["loo_roc_auc"], exp30["procrustes_v5_to_basque_control"]["loo_roc_auc"])
        self.assertGreater(exp30["procrustes_v5_to_egyptian_aes"]["loo_roc_auc"], exp30["procrustes_v5_to_finnish_control"]["loo_roc_auc"])
        self.assertLess(exp30["procrustes_v5_to_egyptian_aes"]["perm_p"], 0.05)
        # All 10 focus royal stems projected with zero OOV and zero hallucinated validations
        self.assertEqual(len(exp30["three_way_convergence_matrix"]), 10)
        for st, proj in exp30["focus_royal_stem_projections"].items():
            self.assertTrue(proj["in_v5_ppmi_vocab"], f"Focus stem {st} unexpectedly OOV in v5")
        for row in exp30["three_way_convergence_matrix"]:
            self.assertFalse(row["statistically_validated_meaning"])

    def test_reader_v5_ps_verbal_prefix_parsing_strict_blind(self) -> None:
        reader = MeroiticInterlinearReader(strict_blind=True, use_v3_lexicon=True)
        res = reader.analyze_tokens(["psho", "psixrk", "psoheb", "qore"])
        toks = res["tokens"]
        for i in (0, 1, 2):
            self.assertEqual(toks[i]["tier"], "Tier C")
            self.assertEqual(toks[i]["match_type"], "ps_verbal_prefix_parsed")
            self.assertEqual(toks[i]["prefixes"], ["ps"])
            self.assertIn("V.CAUS-[?]", toks[i]["gloss"])
        self.assertEqual(res["tier_counts"].get("Tier B", 0), 0)

    def test_exp31_complete_rem1003_and_rem0094_editions(self) -> None:
        exp31 = json.loads((ROOT / "experiments" / "exp31_reader_v5_and_complete_rem1003_edition" / "metrics.json").read_text(encoding="utf-8"))
        b = exp31["benchmarks"]
        self.assertEqual(b["rem_1003_fhn_complete"]["n_non_lacuna_tokens"], 490)
        self.assertEqual(b["rem_0094_fhn_complete"]["n_non_lacuna_tokens"], 234)
        self.assertEqual(b["rem_1003_fhn_complete"]["tier_b_count"], 0)
        self.assertGreater(b["blind_test_funerary"]["tier_ac_pct"], 81.5)
        self.assertGreaterEqual(b["blind_test_funerary"]["ps_verbal_prefix_parsed"], 40)
        ed1003 = ROOT / "experiments" / "exp31_reader_v5_and_complete_rem1003_edition" / "readable_editions_v5" / "rem_1003_complete_490w_v5.md"
        ed0094 = ROOT / "experiments" / "exp31_reader_v5_and_complete_rem1003_edition" / "readable_editions_v5" / "rem_0094_complete_234w_v5.md"
        self.assertTrue(ed1003.exists() and ed1003.stat().st_size > 25000)
        self.assertTrue(ed0094.exists() and ed0094.stat().st_size > 12000)

    def test_reader_v5_cli_napatan_zones_and_full_mode(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "src.meroitic_reader", "--rem", "REM 0094", "--witness", "fhn", "--max-tokens", "0", "--strict-blind", "--translate", "--napatan-zones", "--format", "json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["n_non_lacuna_tokens"], 234)
        self.assertTrue(payload.get("napatan_zones_attached"))
        self.assertIn("napatan_zone", payload["sov_clauses"][0])

    def test_zero_copyrighted_pdfs_outside_scratch(self) -> None:
        # Only our own MIT-licensed generated monograph is permitted outside scratch/ (gitignored via *.pdf)
        allowed_own = {"Meroitic_Decipherment_Lab_Monograph_EXP00_EXP32.pdf"}
        pdfs = [p for p in ROOT.rglob("*.pdf") if "scratch" not in p.parts and p.name not in allowed_own]
        self.assertEqual(pdfs, [])


if __name__ == "__main__":
    unittest.main()
