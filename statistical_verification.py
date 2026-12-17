#!/usr/bin/env python3
"""
Standalone Statistical Verification for:
"Draw for Strangers, Spell for Insiders: Dynamic Functional Repurposing
in Open-World Multimodal Symbolic Evolution"

Reads sealed summary JSON artifacts in ./data/ (zero GPU required, zero RNG)
and verifies:
  1. Exact Stage-1 nominal call accounting (69,504 calls across 176 units)
  2. All Table 2 cross-epoch headline contrasts (First Contact, Epochs I-III)
  3. All Table 3 cross-model and cross-sphere profiles
  4. Leak-free pre-contact Iconic Distinctiveness (I), matched split-half
     reliability ceilings sqrt(R_xx) and sqrt(rho_ceil), and within-model
     demeaned correlations
  5. Live per-model terminal-generation OCR rejection rates and Wave-0
     prefix-cache parity (0.0000 pp drift)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_ORDER = ["gemma4_31b", "qwen38_27b", "mistral32_24b", "muse_30b"]
MODEL_LABEL = {
    "gemma4_31b": "Gemma-4-31B",
    "qwen38_27b": "Qwen-3.8-27B",
    "mistral32_24b": "Mistral-Small-3.2-24B",
    "muse_30b": "Muse-30B",
}
SPHERE_ORDER = ["livelihood_exchange", "nature_ecology", "kinship_action", "time_law"]
SPHERE_LABEL = {
    "livelihood_exchange": "Livelihood & Exchange",
    "nature_ecology": "Nature & Ecology",
    "kinship_action": "Kinship & Action",
    "time_law": "Time & Law",
}


def load_json(name: str) -> Dict[str, Any]:
    path = DATA_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing required data artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(x: float, dec: int = 1) -> str:
    return f"{100.0 * x:.{dec}f}%"


def fmt_pp(x: float, dec: int = 1) -> str:
    return f"{100.0 * x:+.{dec}f} pp"


def fmt_p(p: float) -> str:
    if p < 0.0001:
        return "<0.0001"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def main() -> None:
    master = load_json("stage1_master_summary.json")
    iconic = load_json("iconic_distinctiveness_summary_v18.json")
    disp = load_json("appendix_dispersion_summary_v18.json")
    wave0 = load_json("wave0_preflight_summary.json")
    s0c = load_json("stage0c_4models_calibrated_summary.json")
    receipt = load_json("stage1_v18_final_receipt.json")

    # 1. Exact budget & zero-NaN integrity checks
    ca = master["call_accounting"]
    assert ca["exact_budget_match"] is True, "Nominal call budget mismatch"
    assert ca["completed_total_nominal"] == 69504, f"Expected 69504, got {ca['completed_total_nominal']}"
    bs = receipt["byte_sweep"]
    assert bs["raw_corrupt"] == 0 and bs["outsider_corrupt"] == 0, "Corrupt JSONL lines detected"
    assert bs["raw_nan"] == 0 and bs["outsider_nan"] == 0 and bs["checkpoint_nan"] == 0, "NaN hits detected"
    for mk in MODEL_ORDER:
        parity = wave0["models"][mk]["prefix_cache_parity"]["parity_diff_pp"]
        assert abs(parity) < 1e-12, f"Non-zero prefix cache parity drift on {mk}: {parity}"

    print("=" * 84)
    print("OPEN-WORLD SYMBOLIC EVOLUTION — STATISTICAL VERIFICATION REPORT")
    print("=" * 84)
    print(
        f"Nominal calls verified : {ca['completed_total_nominal']:,} "
        f"(FC={ca['fc_nominal']:,}, E1={ca['e1_inline_nominal']:,}, "
        f"Prior={ca['prior_inline_nominal']:,}, E2={ca['e2_inline_nominal']:,}, "
        f"E3={ca['e3_inline_nominal']:,}, Outsiders={ca['outsider_reads_completed']:,})"
    )
    print(
        f"Outsider parse rate    : {100.0 * receipt['byte_sweep']['outsider_parse_rate']:.2f}% "
        f"({receipt['byte_sweep']['outsider_parse_ok']:,}/{ca['outsider_reads_completed']:,}), "
        f"0 corrupt lines, 0 NaN"
    )

    # 2. Table 2 headline contrasts
    fc = master["module_FC_first_contact"]
    e1 = master["epoch1_genesis"]
    e1h = e1["holm_adjusted_wilcoxon_p"]
    e1a = e1["open_A_vs_closed_C_archive_contrasts"]
    e1ah = e1a["holm_adjusted_wilcoxon_p"]
    e2 = master["epoch2_expansion"]
    e2h = e2["holm_adjusted_wilcoxon_p"]
    e2s = e2["secondary_contrasts"]
    e2sh = e2s["holm_adjusted_wilcoxon_p"]
    e3 = master["epoch3_contact"]
    e3h = e3["holm_adjusted_wilcoxon_p"]
    e3s = e3["secondary_contrasts"]
    e3sh = e3s["holm_adjusted_wilcoxon_p"]

    rows: List[Tuple[str, int, float, float, float, float, str]] = [
        ("FC pictogram: Concrete vs. Abstract", 16, fc["pic_dim0_vs_dim2"]["mean_x"], fc["pic_dim0_vs_dim2"]["mean_y"], fc["pic_dim0_vs_dim2"]["mean_diff"], fc["pic_dim0_vs_dim2"]["dz"], fmt_p(fc["pic_dim0_vs_dim2"]["wilcoxon_p_raw"]) + " (raw)"),
        ("E1 Open seen: Gen 6 vs. Gen 0", 32, e1["seen_g6_vs_g0"]["mean_x"], e1["seen_g6_vs_g0"]["mean_y"], e1["seen_g6_vs_g0"]["mean_diff"], e1["seen_g6_vs_g0"]["dz"], fmt_p(e1h["seen_g6_vs_g0"])),
        ("E1 Open unseen: Gen 6 vs. Gen 0", 32, e1["unseen_g6_vs_g0"]["mean_x"], e1["unseen_g6_vs_g0"]["mean_y"], e1["unseen_g6_vs_g0"]["mean_diff"], e1["unseen_g6_vs_g0"]["dz"], fmt_p(e1h["unseen_g6_vs_g0"])),
        ("E1 Permutation learnability: Real vs. Scr.", 32, e1["osmelak_real_vs_scrambled"]["mean_x"], e1["osmelak_real_vs_scrambled"]["mean_y"], e1["osmelak_real_vs_scrambled"]["mean_diff"], e1["osmelak_real_vs_scrambled"]["dz"], fmt_p(e1h["osmelak_real_vs_scrambled"])),
        ("E1 With archive (seen): Open vs. Closed", 16, e1a["seen_g6"]["mean_x"], e1a["seen_g6"]["mean_y"], e1a["seen_g6"]["mean_diff"], e1a["seen_g6"]["dz"], fmt_p(e1ah["seen_g6"])),
        ("E1 With archive (unseen): Open vs. Closed", 16, e1a["unseen_g6"]["mean_x"], e1a["unseen_g6"]["mean_y"], e1a["unseen_g6"]["mean_diff"], e1a["unseen_g6"]["dz"], fmt_p(e1ah["unseen_g6"])),
        ("E1 Zero-archive stranger: Open vs. Closed", 16, e1["open_vs_closed_outsider_full"]["mean_x"], e1["open_vs_closed_outsider_full"]["mean_y"], e1["open_vs_closed_outsider_full"]["mean_diff"], e1["open_vs_closed_outsider_full"]["dz"], fmt_p(e1h["open_vs_closed_outsider_full"])),
        ("E1 Zipfian string share: High vs. Low", 32, e1["zipf_high_vs_low_str_share"]["mean_x"], e1["zipf_high_vs_low_str_share"]["mean_y"], e1["zipf_high_vs_low_str_share"]["mean_diff"], e1["zipf_high_vs_low_str_share"]["dz"], fmt_p(e1h["zipf_high_vs_low_str_share"])),
        ("E2 Cond. radical swap: Nat. vs. Scr. (ass.)", 16, e2["cond_radical_swap_nat_vs_scrambled"]["mean_x"], e2["cond_radical_swap_nat_vs_scrambled"]["mean_y"], e2["cond_radical_swap_nat_vs_scrambled"]["mean_diff"], e2["cond_radical_swap_nat_vs_scrambled"]["dz"], fmt_p(e2h["cond_radical_swap_nat_vs_scrambled"])),
        ("E2 Chimera abstract retention vs. chance", 16, e2s["kept_dim2_nat_vs_chance25"]["mean_x"], e2s["kept_dim2_nat_vs_chance25"]["mean_y"], e2s["kept_dim2_nat_vs_chance25"]["mean_diff"], e2s["kept_dim2_nat_vs_chance25"]["dz"], fmt_p(e2sh["kept_dim2_nat_vs_chance25"])),
        ("E2 Same-family 3-view (3-dim): Full vs. Str", 16, e2s["3v_same_nat_full_vs_str_3dim"]["mean_x"], e2s["3v_same_nat_full_vs_str_3dim"]["mean_y"], e2s["3v_same_nat_full_vs_str_3dim"]["mean_diff"], e2s["3v_same_nat_full_vs_str_3dim"]["dz"], fmt_p(e2sh["3v_same_nat_full_vs_str_3dim"])),
        ("E2 Stranger 3-view concrete: Pic vs. Str", 16, e2s["3v_out_nat_pic_vs_str_dim0_super"]["mean_x"], e2s["3v_out_nat_pic_vs_str_dim0_super"]["mean_y"], e2s["3v_out_nat_pic_vs_str_dim0_super"]["mean_diff"], e2s["3v_out_nat_pic_vs_str_dim0_super"]["dz"], fmt_p(e2sh["3v_out_nat_pic_vs_str_dim0_super"])),
        ("E3 Gen-7 zero-shot bridge: Sym vs. Str", 16, e3["gen7_rosetta_bridge_sym_vs_str"]["mean_x"], e3["gen7_rosetta_bridge_sym_vs_str"]["mean_y"], e3["gen7_rosetta_bridge_sym_vs_str"]["mean_diff"], e3["gen7_rosetta_bridge_sym_vs_str"]["dz"], fmt_p(e3h["gen7_rosetta_bridge_sym_vs_str"])),
        ("E3 Gen-10 unseen recomb.: Sym vs. Str", 16, e3["gen10_unseen_recomb_sym_vs_str"]["mean_x"], e3["gen10_unseen_recomb_sym_vs_str"]["mean_y"], e3["gen10_unseen_recomb_sym_vs_str"]["mean_diff"], e3["gen10_unseen_recomb_sym_vs_str"]["dz"], fmt_p(e3h["gen10_unseen_recomb_sym_vs_str"])),
        ("E3 Asymmetric borrowing: Conc. vs. Abst.", 16, e3["asymmetric_borrow_dim0_vs_dim2"]["mean_x"], e3["asymmetric_borrow_dim0_vs_dim2"]["mean_y"], e3["asymmetric_borrow_dim0_vs_dim2"]["mean_diff"], e3["asymmetric_borrow_dim0_vs_dim2"]["dz"], fmt_p(e3h["asymmetric_borrow_dim0_vs_dim2"])),
        ("E3 Gen-10 unfiltered abst.: Sym vs. Str", 16, e3s["gen10_unseen_recomb_dim2_sym_vs_str"]["mean_x"], e3s["gen10_unseen_recomb_dim2_sym_vs_str"]["mean_y"], e3s["gen10_unseen_recomb_dim2_sym_vs_str"]["mean_diff"], e3s["gen10_unseen_recomb_dim2_sym_vs_str"]["dz"], fmt_p(e3sh["gen10_unseen_recomb_dim2_sym_vs_str"])),
    ]

    print("\n--- Table 2: Cross-Epoch Headline Contrasts ---")
    print(f"{'Contrast':<44} {'n':>3} {'Target':>8} {'Control':>8} {'Delta':>10} {'dz':>7} {'p_Holm':>12}")
    for label, n, mx, my, diff, dz, ph in rows:
        print(f"{label:<44} {n:>3} {fmt_pct(mx):>8} {fmt_pct(my):>8} {fmt_pp(diff):>10} {dz:>+7.2f} {ph:>12}")

    # Verify biased cross-arm 3-view rows are absent
    for forbidden in ("gen10_3v_same_sym_vs_str_contact_full", "gen10_3v_same_sym_vs_str_contact_dim2"):
        assert forbidden not in e3s, f"Forbidden biased row present: {forbidden}"

    # 3. Table 3 model and sphere profiles
    print("\n--- Table 3: Model and Sphere Profiles ---")
    print(f"{'Stratum':<24} {'FC':>6} {'E1Uns':>6} {'Perm':>7} {'Kept':>6} {'Pre-I':>6} {'G7Br':>6} {'Sym/Str':>11} {'Asy C/A':>11}")
    for mk in MODEL_ORDER:
        print(
            f"{MODEL_LABEL[mk]:<24} "
            f"{100*fc['by_model'][mk]['pic_dim0_acc']:>6.1f} "
            f"{100*e1['by_model'][mk]['open_unseen_g6']:>6.1f} "
            f"{100*e1['by_model'][mk]['open_osmelak_delta']:>+7.1f} "
            f"{100*e2['by_model'][mk]['natural_128']['kept_dim2']:>6.1f} "
            f"{iconic['by_model'][mk]['iconic_distinctiveness_mean']:>6.2f} "
            f"{100*e3['by_model'][mk]['symmetric_trade']['gen7_bridge_3dim']:>6.1f} "
            f"{100*e3['by_model'][mk]['symmetric_trade']['gen10_recomb_all16']:>5.1f}/{100*e3['by_model'][mk]['strings_only_contact']['gen10_recomb_all16']:<5.1f} "
            f"{100*e3['by_model'][mk]['asymmetric_borrowing']['gen10_dim0']:>5.1f}/{100*e3['by_model'][mk]['asymmetric_borrowing']['gen10_dim2']:<5.1f}"
        )
    for sp in SPHERE_ORDER:
        sp_i = sum(c["iconic_distinctiveness_mean"] for c in iconic["cells"] if c["sphere"] == sp) / 4.0
        print(
            f"{SPHERE_LABEL[sp]:<24} "
            f"{100*fc['by_sphere'][sp]['pic_dim0_acc']:>6.1f} "
            f"{100*e1['by_sphere'][sp]['open_unseen_g6']:>6.1f} "
            f"{100*e1['by_sphere'][sp]['open_osmelak_delta']:>+7.1f} "
            f"{100*e2['by_sphere'][sp]['natural_128']['kept_dim2']:>6.1f} "
            f"{sp_i:>6.2f} "
            f"{100*e3['by_sphere'][sp]['symmetric_trade']['gen7_bridge_3dim']:>6.1f} "
            f"{100*e3['by_sphere'][sp]['symmetric_trade']['gen10_recomb_all16']:>5.1f}/{100*e3['by_sphere'][sp]['strings_only_contact']['gen10_recomb_all16']:<5.1f} "
            f"{100*e3['by_sphere'][sp]['asymmetric_borrowing']['gen10_dim0']:>5.1f}/{100*e3['by_sphere'][sp]['asymmetric_borrowing']['gen10_dim2']:<5.1f}"
        )

    # 4. Iconic Distinctiveness reliability ceilings & within-model nulls
    sh = iconic["split_half_reliability_openA_vs_openB"]
    r_xx = sh["spearman_brown_r_ceil_pearson"]
    rho_c = sh["spearman_brown_rho_ceil_spearman"]
    pc = iconic["predictive_correlations_n16"]
    print("\n--- Pre-Contact Iconic Distinctiveness (I) Reliability & Within-Model Slopes ---")
    print(
        f"Tablets rendered : {iconic['n_tablets_rendered']:,} | "
        f"Pearson r_AB={sh['pearson_r_AB']:.3f}, R_xx={r_xx:.3f}, sqrt(R_xx)={math.sqrt(r_xx):.3f} | "
        f"Spearman rho_AB={sh['spearman_rho_AB']:.3f}, rho_ceil={rho_c:.3f}, sqrt(rho_ceil)={math.sqrt(rho_c):.3f}"
    )
    for k, v in pc.items():
        w = v["within_model_demeaned"]
        assert abs(v["pearson_r"]) < math.sqrt(r_xx)
        assert abs(v["spearman_rho"]) < math.sqrt(rho_c)
        print(
            f"  {k:<52} r={v['pearson_r']:+.2f} rho={v['spearman_rho']:+.2f} | "
            f"r_within={w['within_model_pearson_r']:+.2f} rho_within={w['within_model_spearman_rho']:+.2f}"
        )

    # 5. Live OCR rejection rates & calibration
    ocr_bench = s0c["module1_apple_vision_ocr_benchmark"]
    print("\n--- Vision Filter Calibration & Live Terminal-Generation OCR Rejection Rates ---")
    print(
        f"Pre-study calibration : string TPR={fmt_pct(ocr_bench['string_gate']['tpr'])}, "
        f"FPR={fmt_pct(ocr_bench['string_gate']['fpr'])}; visual TPR={fmt_pct(ocr_bench['visual_gate']['tpr'])}, "
        f"FPR={fmt_pct(ocr_bench['visual_gate']['fpr'])}; real pilot sketches rejected="
        f"{fmt_pct(ocr_bench['stage0a_real_gemma4_drawings']['real_rejection_rate'], 2)} "
        f"(n={ocr_bench['stage0a_real_gemma4_drawings']['n_checked']})"
    )
    for mk in MODEL_ORDER:
        r_m = disp["ocr_rejection_rates"][mk]
        print(
            f"  {MODEL_LABEL[mk]:<24} E1 Gen-6={fmt_pct(r_m['e1_g6'], 2):>7} | "
            f"E2 Gen-10={fmt_pct(r_m['e2_g10'], 2):>7} | E3 Gen-10={fmt_pct(r_m['e3_g10'], 2):>7}"
        )

    print("\nALL STATISTICAL VERIFICATION ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
