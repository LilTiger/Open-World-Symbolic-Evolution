#!/usr/bin/env python3
"""
Route 2 v18 Stage-1 Deterministic Statistical Aggregator & Frozen LaTeX Macro Generator.

Reads atomic Wave checkpoints & deferred outsider results (zero hard-coded numbers, zero RNG),
computes:
- Exact nominal & actual logged JSONL call counts across all Waves (verifying 69,504 total)
- Epoch I: 4-Sphere Gen-0 depictability gradients, Epoch I Gen 0->6 seen & unseen deltas,
  High vs Low Zipf abbreviation & cost slopes, Osmelak permutation systematicity delta,
  Open vs Closed (n=16 pairs) & Prior-Chain contrast, Friedman cross-sphere invariance
- Epoch II: Natural 64->128 vs Static 64 vs Scrambled-Taxon 64->128 (n=16 independent pairs),
  unconditional & strict conditional (unswapped_orig_super==1) Novel-Chimera Radical-Swap rates,
  strict is_hybrid_msg 3-View synergistic disambiguation gain
- Epoch III: 16 truly independent disjoint sister pairs (III-A Symmetric Trade, III-B Asymmetric
  Borrowing, III-C Strings-Only Ablation, III-Null Scrambled Donor), Gen-7 Rosetta Bridge,
  Gen-10 directional unseen recombinations (A->B, B->A vs 0.5*(A_Gen6+B_Gen6)), Tadmor dim0 vs dim2 transfer
- Paired t-test + exact two-sided Wilcoxon signed-rank + Holm-Bonferroni correction
- Auto-generates `manuscript/macros_v18_stage1_frozen.tex` with `% src: file::json_path` & SHA-256!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, ttest_rel, wilcoxon

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import stage1_config as cfg  # noqa: E402


def _mean(vals: Sequence[float]) -> float:
    return round(float(np.mean(vals)), 4) if vals else 0.0


def _fmt_p(p: float) -> float:
    p = float(p)
    if math.isnan(p) or math.isinf(p):
        return 1.0
    if p <= 0.0:
        return 0.0
    if p >= 1e-4:
        return round(p, 6)
    return float(f"{p:.6e}")


def _holm_bonferroni(p_map: Dict[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni FWER adjustment preserving key names and sub-1e-6 precision."""
    if not p_map:
        return {}
    items = sorted(p_map.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p_val) in enumerate(items):
        scaled = min(1.0, float(p_val) * (m - idx))
        running_max = max(running_max, scaled)
        adj[k] = _fmt_p(running_max)
    return {k: adj[k] for k in p_map.keys()}


def _paired_tests(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = int(len(xa))
    assert n == len(ya)
    if n < 2:
        return {
            "n": n, "mean_x": _mean(x), "mean_y": _mean(y), "mean_diff": 0.0,
            "dz": 0.0, "t_p": 1.0, "t_p_raw": 1.0, "wilcoxon_p": 1.0, "wilcoxon_p_raw": 1.0,
        }
    diff = xa - ya
    sd = float(np.std(diff, ddof=1))
    dz = float(np.mean(diff) / sd) if sd > 1e-12 else 0.0
    if sd <= 1e-12:
        t_p = 1.0
    else:
        _, t_p = ttest_rel(xa, ya)
        t_p = float(t_p) if not math.isnan(float(t_p)) else 1.0
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        w_p = 1.0
    else:
        try:
            _, w_p = wilcoxon(nz, alternative="two-sided", method="exact" if len(nz) <= 25 else "auto")
            w_p = float(w_p) if not math.isnan(float(w_p)) else 1.0
        except Exception:
            w_p = 1.0
    return {
        "n": n,
        "mean_x": round(float(np.mean(xa)), 4),
        "mean_y": round(float(np.mean(ya)), 4),
        "mean_diff": round(float(np.mean(diff)), 4),
        "dz": round(dz, 4),
        "t_p": _fmt_p(t_p),
        "t_p_raw": float(t_p),
        "wilcoxon_p": _fmt_p(w_p),
        "wilcoxon_p_raw": float(w_p),
    }


def _load_ckpts(ckpt_dir: Path, prefix: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not ckpt_dir.exists():
        return out
    for p in sorted(ckpt_dir.glob(f"{prefix}*.json")):
        if p.name.endswith("_progress.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        out[d["unit_id"]] = d
    return out


def _load_outsider_results(results_dir: Path, patterns: Sequence[str] = ("outsider_results_*.jsonl",)) -> Dict[str, List[Dict[str, Any]]]:
    by_unit: Dict[str, List[Dict[str, Any]]] = {}
    seen_task_ids = set()
    files: List[Path] = []
    for pat in patterns:
        for p in sorted(results_dir.glob(pat)):
            if p not in files:
                files.append(p)
    for p in files:
        for r in cfg.safe_read_jsonl(p, truncate_corrupt_tail=False):
            tid = r.get("task_id")
            if tid in seen_task_ids:
                continue
            seen_task_ids.add(tid)
            by_unit.setdefault(r["unit_id"], []).append(r)
    return by_unit


def _extract_three_view_same_family_unit(unit_d: Dict[str, Any], require_hybrid: bool = True) -> Dict[str, float] | None:
    """3-view same-family disambiguation means for a single unit."""
    rows = [r for r in unit_d.get("three_view_same_family_g10", []) if (not require_hybrid or r.get("is_hybrid_msg"))]
    if not rows:
        return None
    full_3d, pic_3d, str_3d, max_single_3d = [], [], [], []
    full_d0s, pic_d0s, str_d0s = [], [], []
    full_d2, pic_d2, str_d2 = [], [], []
    for r in rows:
        v = r.get("same_family_views", {})
        vf, vp, vs = v.get("full"), v.get("picture_only"), v.get("string_only")
        if not (vf and vp and vs):
            continue
        f3 = vf["correct_dims"] / 3.0
        p3 = vp["correct_dims"] / 3.0
        s3 = vs["correct_dims"] / 3.0
        full_3d.append(f3)
        pic_3d.append(p3)
        str_3d.append(s3)
        max_single_3d.append(max(p3, s3))
        full_d0s.append(float(vf["correct_dim0_super"]))
        pic_d0s.append(float(vp["correct_dim0_super"]))
        str_d0s.append(float(vs["correct_dim0_super"]))
        full_d2.append(float(vf["correct_dim2"]))
        pic_d2.append(float(vp["correct_dim2"]))
        str_d2.append(float(vs["correct_dim2"]))
    if not full_3d:
        return None
    return {
        "n_hybrid_items": len(full_3d),
        "full_3dim": _mean(full_3d),
        "pic_3dim": _mean(pic_3d),
        "str_3dim": _mean(str_3d),
        "max_single_3dim": _mean(max_single_3d),
        "full_dim0_super": _mean(full_d0s),
        "pic_dim0_super": _mean(pic_d0s),
        "str_dim0_super": _mean(str_d0s),
        "full_dim2": _mean(full_d2),
        "pic_dim2": _mean(pic_d2),
        "str_dim2": _mean(str_d2),
    }


def _extract_three_view_outsider_unit(outsider_rows: Sequence[Dict[str, Any]], require_hybrid: bool = True) -> Dict[str, float] | None:
    """3-view zero-archive outsider means for a single unit."""
    hyb = [r for r in outsider_rows if (not require_hybrid or r.get("is_hybrid_msg"))]
    if not hyb:
        return None
    by_view: Dict[str, List[Dict[str, Any]]] = {"full": [], "picture_only": [], "string_only": []}
    for r in hyb:
        vw = r.get("view")
        if vw in by_view:
            by_view[vw].append(r["result"])
    if not (by_view["full"] and by_view["picture_only"] and by_view["string_only"]):
        return None
    return {
        "n_full": len(by_view["full"]),
        "full_3dim": _mean([x["correct_dims"] / 3.0 for x in by_view["full"]]),
        "pic_3dim": _mean([x["correct_dims"] / 3.0 for x in by_view["picture_only"]]),
        "str_3dim": _mean([x["correct_dims"] / 3.0 for x in by_view["string_only"]]),
        "full_dim0_super": _mean([float(x["correct_dim0_super"]) for x in by_view["full"]]),
        "pic_dim0_super": _mean([float(x["correct_dim0_super"]) for x in by_view["picture_only"]]),
        "str_dim0_super": _mean([float(x["correct_dim0_super"]) for x in by_view["string_only"]]),
        "full_dim2": _mean([float(x["correct_dim2"]) for x in by_view["full"]]),
        "pic_dim2": _mean([float(x["correct_dim2"]) for x in by_view["picture_only"]]),
        "str_dim2": _mean([float(x["correct_dim2"]) for x in by_view["string_only"]]),
    }


def aggregate_stage1(
    results_dir: Path,
    write_macros: bool = False,
    wave1_only: bool = False,
    wave2_only: bool = False,
    out_path: Path | None = None,
) -> Dict[str, Any]:
    ckpt_dir = results_dir / "checkpoints"
    fc = _load_ckpts(ckpt_dir, "fc_")
    e1 = _load_ckpts(ckpt_dir, "e1_")
    prior = _load_ckpts(ckpt_dir, "prior_")
    e2 = {} if wave1_only else _load_ckpts(ckpt_dir, "e2_")
    e3 = {} if (wave1_only or wave2_only) else _load_ckpts(ckpt_dir, "e3_")
    if wave1_only:
        out_pats: Tuple[str, ...] = ("outsider_results_wave1*.jsonl",)
    elif wave2_only:
        out_pats = ("outsider_results_wave1*.jsonl", "outsider_results_wave2*.jsonl")
    else:
        out_pats = ("outsider_results_*.jsonl",)
    outsiders_by_unit = _load_outsider_results(results_dir, patterns=out_pats)

    nominal_fc = sum(d["nominal_calls"] for d in fc.values())
    nominal_e1_in = sum(d["nominal_inline_calls"] for d in e1.values())
    nominal_prior_in = sum(d["nominal_inline_calls"] for d in prior.values())
    nominal_e2_in = sum(d["nominal_inline_calls"] for d in e2.values())
    nominal_e3_in = sum(d["nominal_inline_calls"] for d in e3.values())
    nominal_outsiders_done = sum(len(v) for v in outsiders_by_unit.values())
    total_nominal_completed = (
        nominal_fc + nominal_e1_in + nominal_prior_in + nominal_e2_in + nominal_e3_in + nominal_outsiders_done
    )

    # 1. FC Summary across 4 spheres & 4 models
    fc_pic_d0 = [d["modes"]["picture_only"]["summary"]["dim0_acc"] for d in fc.values()]
    fc_pic_d2 = [d["modes"]["picture_only"]["summary"]["dim2_acc"] for d in fc.values()]
    fc_str_3d = [d["modes"]["string_only"]["summary"]["mean_3dim_acc"] for d in fc.values()]
    fc_hyb_3d = [d["modes"]["hybrid"]["summary"]["mean_3dim_acc"] for d in fc.values()]

    fc_by_model: Dict[str, Dict[str, float]] = {}
    for mk in cfg.MODEL_ORDER:
        m_vals = [d for d in fc.values() if d["model_key"] == mk]
        if m_vals:
            fc_by_model[mk] = {
                "n_spheres": len(m_vals),
                "pic_dim0_acc": _mean([d["modes"]["picture_only"]["summary"]["dim0_acc"] for d in m_vals]),
                "pic_dim2_acc": _mean([d["modes"]["picture_only"]["summary"]["dim2_acc"] for d in m_vals]),
                "pic_dim0_minus_dim2": _mean([
                    d["modes"]["picture_only"]["summary"]["dim0_acc"] - d["modes"]["picture_only"]["summary"]["dim2_acc"]
                    for d in m_vals
                ]),
                "string_only_3dim": _mean([d["modes"]["string_only"]["summary"]["mean_3dim_acc"] for d in m_vals]),
                "hybrid_3dim": _mean([d["modes"]["hybrid"]["summary"]["mean_3dim_acc"] for d in m_vals]),
            }

    fc_by_sphere: Dict[str, Dict[str, float]] = {}
    for sp in cfg.SPHERE_ORDER:
        s_vals = [d for d in fc.values() if d["sphere"] == sp]
        if s_vals:
            fc_by_sphere[sp] = {
                "n_models": len(s_vals),
                "pic_dim0_acc": _mean([d["modes"]["picture_only"]["summary"]["dim0_acc"] for d in s_vals]),
                "pic_dim2_acc": _mean([d["modes"]["picture_only"]["summary"]["dim2_acc"] for d in s_vals]),
                "pic_dim0_minus_dim2": _mean([
                    d["modes"]["picture_only"]["summary"]["dim0_acc"] - d["modes"]["picture_only"]["summary"]["dim2_acc"]
                    for d in s_vals
                ]),
                "string_only_3dim": _mean([d["modes"]["string_only"]["summary"]["mean_3dim_acc"] for d in s_vals]),
                "hybrid_3dim": _mean([d["modes"]["hybrid"]["summary"]["mean_3dim_acc"] for d in s_vals]),
            }

    # 2. Epoch I Summary (Open n=32, Open vs Closed n=16 pairs, Prior n=8)
    e1_open = [d for d in e1.values() if d["is_open"]]
    e1_open_a = {(d["model_key"], d["sphere"]): d for d in e1.values() if d["arm"] == "open_A"}
    e1_open_b = {(d["model_key"], d["sphere"]): d for d in e1.values() if d["arm"] == "open_B"}
    e1_closed = {(d["model_key"], d["sphere"]): d for d in e1.values() if d["arm"] == "closed_C"}
    prior_by_key = {(d["model_key"], d["sphere"]): d for d in prior.values()}

    e1_g0_seen = [d["gen_summaries"]["gen_0"]["all_seen"]["mean_3dim_acc"] for d in e1_open]
    e1_g6_seen = [d["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] for d in e1_open]
    e1_g0_unseen = [d["unseen_summaries"]["gen_0"]["mean_3dim_acc"] for d in e1_open]
    e1_g6_unseen = [d["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for d in e1_open]
    e1_zipf_high_str = [d["gen_summaries"]["gen_6"]["high_zipf"]["string_slot_share"] for d in e1_open]
    e1_zipf_low_str = [d["gen_summaries"]["gen_6"]["low_zipf"]["string_slot_share"] for d in e1_open]
    e1_zipf_high_cost = [d["gen_summaries"]["gen_6"]["high_zipf"]["mean_cost"] for d in e1_open]
    e1_zipf_low_cost = [d["gen_summaries"]["gen_6"]["low_zipf"]["mean_cost"] for d in e1_open]
    e1_osm_real = [d["osmelak_permutation_probe"]["real_archive_3dim_acc"] for d in e1_open]
    e1_osm_perm = [d["osmelak_permutation_probe"]["scrambled_archive_3dim_acc"] for d in e1_open]

    # Deterministic open_A vs closed_C archive-grounded contrasts (n=16 paired (model, sphere) cells)
    oc_arch_keys = sorted(set(e1_open_a.keys()) & set(e1_closed.keys()))
    oc_open_seen_g6 = [e1_open_a[k]["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] for k in oc_arch_keys]
    oc_closed_seen_g6 = [e1_closed[k]["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] for k in oc_arch_keys]
    oc_open_unseen_g6 = [e1_open_a[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for k in oc_arch_keys]
    oc_closed_unseen_g6 = [e1_closed[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for k in oc_arch_keys]
    oc_open_seen_net = [
        e1_open_a[k]["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"]
        - e1_open_a[k]["gen_summaries"]["gen_0"]["all_seen"]["mean_3dim_acc"]
        for k in oc_arch_keys
    ]
    oc_closed_seen_net = [
        e1_closed[k]["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"]
        - e1_closed[k]["gen_summaries"]["gen_0"]["all_seen"]["mean_3dim_acc"]
        for k in oc_arch_keys
    ]
    oc_open_unseen_net = [
        e1_open_a[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"]
        - e1_open_a[k]["unseen_summaries"]["gen_0"]["mean_3dim_acc"]
        for k in oc_arch_keys
    ]
    oc_closed_unseen_net = [
        e1_closed[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"]
        - e1_closed[k]["unseen_summaries"]["gen_0"]["mean_3dim_acc"]
        for k in oc_arch_keys
    ]
    oc_open_osm = [
        e1_open_a[k]["osmelak_permutation_probe"]["real_archive_3dim_acc"]
        - e1_open_a[k]["osmelak_permutation_probe"]["scrambled_archive_3dim_acc"]
        for k in oc_arch_keys
    ]
    oc_closed_osm = [
        e1_closed[k]["osmelak_permutation_probe"]["real_archive_3dim_acc"]
        - e1_closed[k]["osmelak_permutation_probe"]["scrambled_archive_3dim_acc"]
        for k in oc_arch_keys
    ]
    oc_archive_tests = {
        "seen_g6": _paired_tests(oc_open_seen_g6, oc_closed_seen_g6),
        "unseen_g6": _paired_tests(oc_open_unseen_g6, oc_closed_unseen_g6),
        "seen_net_g0": _paired_tests(oc_open_seen_net, oc_closed_seen_net),
        "unseen_net_g0": _paired_tests(oc_open_unseen_net, oc_closed_unseen_net),
        "osmelak_delta": _paired_tests(oc_open_osm, oc_closed_osm),
    }
    oc_archive_holm = _holm_bonferroni({k: v["wilcoxon_p_raw"] for k, v in oc_archive_tests.items()})

    e1_by_model: Dict[str, Dict[str, Any]] = {}
    for mk in cfg.MODEL_ORDER:
        m_open = [d for d in e1_open if d["model_key"] == mk]
        m_closed = [d for d in e1.values() if d["arm"] == "closed_C" and d["model_key"] == mk]
        m_prior = [d for d in prior.values() if d["model_key"] == mk]
        if m_open:
            e1_by_model[mk] = {
                "n_open": len(m_open),
                "open_seen_g0": _mean([d["gen_summaries"]["gen_0"]["all_seen"]["mean_3dim_acc"] for d in m_open]),
                "open_seen_g6": _mean([d["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] for d in m_open]),
                "open_seen_net_g0": _mean([
                    d["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] - d["gen_summaries"]["gen_0"]["all_seen"]["mean_3dim_acc"]
                    for d in m_open
                ]),
                "open_unseen_g0": _mean([d["unseen_summaries"]["gen_0"]["mean_3dim_acc"] for d in m_open]),
                "open_unseen_g6": _mean([d["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for d in m_open]),
                "open_unseen_net_g0": _mean([
                    d["unseen_summaries"]["gen_6"]["mean_3dim_acc"] - d["unseen_summaries"]["gen_0"]["mean_3dim_acc"]
                    for d in m_open
                ]),
                "open_osmelak_real": _mean([d["osmelak_permutation_probe"]["real_archive_3dim_acc"] for d in m_open]),
                "open_osmelak_scrambled": _mean([d["osmelak_permutation_probe"]["scrambled_archive_3dim_acc"] for d in m_open]),
                "open_osmelak_delta": _mean([
                    d["osmelak_permutation_probe"]["real_archive_3dim_acc"] - d["osmelak_permutation_probe"]["scrambled_archive_3dim_acc"]
                    for d in m_open
                ]),
                "closed_seen_g6": _mean([d["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] for d in m_closed]),
                "closed_unseen_g6": _mean([d["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for d in m_closed]),
                "prior_seen_g6": _mean([d["gen_summaries"]["gen_6"]["mean_3dim_acc"] for d in m_prior]),
                "prior_unseen_g0": _mean([d["unseen_summaries"]["gen_0"]["mean_3dim_acc"] for d in m_prior]),
                "prior_unseen_g6": _mean([d["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for d in m_prior]),
            }

    e1_by_sphere: Dict[str, Dict[str, Any]] = {}
    for sp in cfg.SPHERE_ORDER:
        s_open = [d for d in e1_open if d["sphere"] == sp]
        s_closed = [d for d in e1.values() if d["arm"] == "closed_C" and d["sphere"] == sp]
        if s_open:
            e1_by_sphere[sp] = {
                "n_open": len(s_open),
                "open_seen_g0": _mean([d["gen_summaries"]["gen_0"]["all_seen"]["mean_3dim_acc"] for d in s_open]),
                "open_seen_g6": _mean([d["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] for d in s_open]),
                "open_seen_net_g0": _mean([
                    d["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] - d["gen_summaries"]["gen_0"]["all_seen"]["mean_3dim_acc"]
                    for d in s_open
                ]),
                "open_unseen_g0": _mean([d["unseen_summaries"]["gen_0"]["mean_3dim_acc"] for d in s_open]),
                "open_unseen_g6": _mean([d["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for d in s_open]),
                "open_unseen_net_g0": _mean([
                    d["unseen_summaries"]["gen_6"]["mean_3dim_acc"] - d["unseen_summaries"]["gen_0"]["mean_3dim_acc"]
                    for d in s_open
                ]),
                "open_osmelak_delta": _mean([
                    d["osmelak_permutation_probe"]["real_archive_3dim_acc"] - d["osmelak_permutation_probe"]["scrambled_archive_3dim_acc"]
                    for d in s_open
                ]),
                "closed_seen_g6": _mean([d["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] for d in s_closed]),
                "closed_unseen_g6": _mean([d["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for d in s_closed]),
            }

    oc_keys_all = sorted(set(e1_open_a.keys()) & set(e1_closed.keys()))
    oc_open_out, oc_closed_out = [], []
    oc_open_net_g0, oc_closed_net_g0 = [], []
    oc_missing = 0
    for k in oc_keys_all:
        o_g6 = [
            r["result"]["correct_dims"] / 3.0
            for r in outsiders_by_unit.get(e1_open_a[k]["unit_id"], [])
            if r["view"] == "full" and r["probe_prefix"].endswith("_g6_3v")
        ]
        c_g6 = [
            r["result"]["correct_dims"] / 3.0
            for r in outsiders_by_unit.get(e1_closed[k]["unit_id"], [])
            if r["view"] == "full" and r["probe_prefix"].endswith("_g6_3v")
        ]
        if o_g6 and c_g6:
            oc_open_out.append(_mean(o_g6))
            oc_closed_out.append(_mean(c_g6))
            o_g0 = [
                r["result"]["correct_dims"] / 3.0
                for r in outsiders_by_unit.get(e1_open_a[k]["unit_id"], [])
                if r["view"] == "full" and r["probe_prefix"].endswith("_g0_3v")
            ]
            c_g0 = [
                r["result"]["correct_dims"] / 3.0
                for r in outsiders_by_unit.get(e1_closed[k]["unit_id"], [])
                if r["view"] == "full" and r["probe_prefix"].endswith("_g0_3v")
            ]
            if o_g0 and c_g0:
                oc_open_net_g0.append(_mean(o_g6) - _mean(o_g0))
                oc_closed_net_g0.append(_mean(c_g6) - _mean(c_g0))
        else:
            oc_missing += 1

    # Paired social-feedback vs iterated-prior contrasts (n=8 (model, sphere) pairs where prior exists)
    pr_keys = sorted(set(prior_by_key.keys()) & set(e1_open_a.keys()) & set(e1_open_b.keys()))
    pr_open_seen_g6 = [
        0.5 * (
            e1_open_a[k]["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"]
            + e1_open_b[k]["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"]
        )
        for k in pr_keys
    ]
    pr_prior_seen_g6 = [prior_by_key[k]["gen_summaries"]["gen_6"]["mean_3dim_acc"] for k in pr_keys]
    pr_open_unseen_g6 = [
        0.5 * (
            e1_open_a[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"]
            + e1_open_b[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"]
        )
        for k in pr_keys
    ]
    pr_prior_unseen_g6 = [prior_by_key[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for k in pr_keys]
    pr_open_seen_net = [
        0.5 * (
            (e1_open_a[k]["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] - e1_open_a[k]["gen_summaries"]["gen_0"]["all_seen"]["mean_3dim_acc"])
            + (e1_open_b[k]["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] - e1_open_b[k]["gen_summaries"]["gen_0"]["all_seen"]["mean_3dim_acc"])
        )
        for k in pr_keys
    ]
    pr_prior_seen_net = [
        prior_by_key[k]["gen_summaries"]["gen_6"]["mean_3dim_acc"]
        - prior_by_key[k]["gen_summaries"]["gen_0"]["mean_3dim_acc"]
        for k in pr_keys
    ]
    pr_open_unseen_net = [
        0.5 * (
            (e1_open_a[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"] - e1_open_a[k]["unseen_summaries"]["gen_0"]["mean_3dim_acc"])
            + (e1_open_b[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"] - e1_open_b[k]["unseen_summaries"]["gen_0"]["mean_3dim_acc"])
        )
        for k in pr_keys
    ]
    pr_prior_unseen_net = [
        prior_by_key[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"]
        - prior_by_key[k]["unseen_summaries"]["gen_0"]["mean_3dim_acc"]
        for k in pr_keys
    ]

    # Cross-sphere Friedman invariance on Gen-6 seen accuracy (strictly intersecting common blocks across all 4 spheres!)
    friedman_p = 1.0
    by_sp_block: Dict[str, Dict[Tuple[str, str], float]] = {sp: {} for sp in cfg.SPHERE_ORDER}
    for d in e1_open:
        by_sp_block[d["sphere"]][(d["model_key"], d["arm"])] = d["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"]
    common_blocks = sorted(set.intersection(*(set(by_sp_block[sp].keys()) for sp in cfg.SPHERE_ORDER))) if all(by_sp_block.values()) else []
    if len(common_blocks) >= 2:
        sp_vecs = [[by_sp_block[sp][bk] for bk in common_blocks] for sp in cfg.SPHERE_ORDER]
        try:
            _, fp = friedmanchisquare(*sp_vecs)
            friedman_p = round(float(fp), 6) if not math.isnan(float(fp)) else 1.0
        except Exception:
            friedman_p = 1.0

    friedman_model_mean_p = 1.0
    by_sp_model: Dict[str, Dict[str, float]] = {sp: {} for sp in cfg.SPHERE_ORDER}
    for sp in cfg.SPHERE_ORDER:
        for mk in cfg.MODEL_ORDER:
            vals = [d["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"] for d in e1_open if d["sphere"] == sp and d["model_key"] == mk]
            if vals:
                by_sp_model[sp][mk] = _mean(vals)
    common_models = sorted(set.intersection(*(set(by_sp_model[sp].keys()) for sp in cfg.SPHERE_ORDER))) if all(by_sp_model.values()) else []
    if len(common_models) >= 2:
        sp_model_vecs = [[by_sp_model[sp][mk] for mk in common_models] for sp in cfg.SPHERE_ORDER]
        try:
            _, fmp = friedmanchisquare(*sp_model_vecs)
            friedman_model_mean_p = round(float(fmp), 6) if not math.isnan(float(fmp)) else 1.0
        except Exception:
            friedman_model_mean_p = 1.0

    # 3. Epoch II Summary (16 paired cells: natural_128 vs static_64 vs scrambled_128; ZERO fake 0.0 on empty denominators!)
    e2_nat = {(d["model_key"], d["sphere"]): d for d in e2.values() if d["branch_arm"] == "natural_128"}
    e2_sta = {(d["model_key"], d["sphere"]): d for d in e2.values() if d["branch_arm"] == "static_64"}
    e2_scr = {(d["model_key"], d["sphere"]): d for d in e2.values() if d["branch_arm"] == "scrambled_128"}
    e2_keys = sorted(set(e2_nat.keys()) & set(e2_sta.keys()) & set(e2_scr.keys()))

    e2_nat_hyb = [e2_nat[k]["gen_summaries"]["gen_10"]["hybrid_msg_rate"] for k in e2_keys]
    e2_sta_hyb = [e2_sta[k]["gen_summaries"]["gen_10"]["hybrid_msg_rate"] for k in e2_keys]
    e2_scr_hyb = [e2_scr[k]["gen_summaries"]["gen_10"]["hybrid_msg_rate"] for k in e2_keys]

    e2_nat_cond_swap, e2_scr_cond_swap = [], []
    e2_cond_missing = 0
    for k in e2_keys:
        nv = e2_nat[k]["radical_swap_novel_chimera"]["cond_switched_to_donor_super"]
        sv = e2_scr[k]["radical_swap_novel_chimera"]["cond_switched_to_donor_super"]
        if nv is not None and sv is not None:
            e2_nat_cond_swap.append(nv)
            e2_scr_cond_swap.append(sv)
        else:
            e2_cond_missing += 1

    e2_nat_cond_nat_swap, e2_scr_cond_nat_swap = [], []
    e2_cond_nat_missing = 0
    for k in e2_keys:
        nv = e2_nat[k]["radical_swap_novel_chimera"].get("cond_switched_to_donor_natural_super")
        sv = e2_scr[k]["radical_swap_novel_chimera"].get("cond_switched_to_donor_natural_super")
        if nv is not None and sv is not None:
            e2_nat_cond_nat_swap.append(nv)
            e2_scr_cond_nat_swap.append(sv)
        else:
            e2_cond_nat_missing += 1

    e2_nat_kept_d2 = [
        e2_nat[k]["radical_swap_novel_chimera"]["kept_orig_tx_rate"]
        for k in e2_keys
        if e2_nat[k]["radical_swap_novel_chimera"]["kept_orig_tx_rate"] is not None
    ]
    e2_sta_kept_d2 = [
        e2_sta[k]["radical_swap_novel_chimera"]["kept_orig_tx_rate"]
        for k in e2_keys
        if e2_sta[k]["radical_swap_novel_chimera"]["kept_orig_tx_rate"] is not None
    ]
    e2_scr_kept_d2 = [
        e2_scr[k]["radical_swap_novel_chimera"]["kept_orig_tx_rate"]
        for k in e2_keys
        if e2_scr[k]["radical_swap_novel_chimera"]["kept_orig_tx_rate"] is not None
    ]
    e2_sta_cond_swap = [
        e2_sta[k]["radical_swap_novel_chimera"]["cond_switched_to_donor_super"]
        for k in e2_keys
        if e2_sta[k]["radical_swap_novel_chimera"]["cond_switched_to_donor_super"] is not None
    ]

    # Deterministic Epoch-II secondary contrasts (accuracies, unconditional swap, 3-view channel modularity, per-model/sphere)
    e2_nat_seen_g10 = [e2_nat[k]["gen_summaries"]["gen_10"]["mean_3dim_acc"] for k in e2_keys]
    e2_sta_seen_g10 = [e2_sta[k]["gen_summaries"]["gen_10"]["mean_3dim_acc"] for k in e2_keys]
    e2_scr_seen_g10 = [e2_scr[k]["gen_summaries"]["gen_10"]["mean_3dim_acc"] for k in e2_keys]
    e2_nat_unseen_g10 = [e2_nat[k]["unseen_summaries"]["gen_10"]["mean_3dim_acc"] for k in e2_keys]
    e2_sta_unseen_g10 = [e2_sta[k]["unseen_summaries"]["gen_10"]["mean_3dim_acc"] for k in e2_keys]
    e2_scr_unseen_g10 = [e2_scr[k]["unseen_summaries"]["gen_10"]["mean_3dim_acc"] for k in e2_keys]
    e2_nat_d0s_g10 = [e2_nat[k]["gen_summaries"]["gen_10"]["dim0_super_acc"] for k in e2_keys]
    e2_scr_d0s_g10 = [e2_scr[k]["gen_summaries"]["gen_10"]["dim0_super_acc"] for k in e2_keys]
    e2_nat_d0sub_g10 = [e2_nat[k]["gen_summaries"]["gen_10"]["dim0_acc"] for k in e2_keys]
    e2_scr_d0sub_g10 = [e2_scr[k]["gen_summaries"]["gen_10"]["dim0_acc"] for k in e2_keys]
    e2_nat_d2_g10 = [e2_nat[k]["gen_summaries"]["gen_10"]["dim2_acc"] for k in e2_keys]
    e2_scr_d2_g10 = [e2_scr[k]["gen_summaries"]["gen_10"]["dim2_acc"] for k in e2_keys]
    e2_nat_uncond_swap = [e2_nat[k]["radical_swap_novel_chimera"]["uncond_switched_to_donor_super"] for k in e2_keys]
    e2_scr_uncond_swap = [e2_scr[k]["radical_swap_novel_chimera"]["uncond_switched_to_donor_super"] for k in e2_keys]

    e2_3v_same_nat = [v for k in e2_keys for v in [_extract_three_view_same_family_unit(e2_nat[k])] if v is not None]
    e2_3v_out_nat = [
        v for k in e2_keys
        for v in [_extract_three_view_outsider_unit(outsiders_by_unit.get(e2_nat[k]["unit_id"], []))]
        if v is not None
    ]
    e2_3v_same_all_arms = {
        arm_name: [v for k in e2_keys for v in [_extract_three_view_same_family_unit(arm_map[k])] if v is not None]
        for arm_name, arm_map in (("natural_128", e2_nat), ("static_64", e2_sta), ("scrambled_128", e2_scr))
    }

    e2_secondary_tests = {
        "seen_g10_nat_vs_static": _paired_tests(e2_nat_seen_g10, e2_sta_seen_g10),
        "seen_g10_nat_vs_scrambled": _paired_tests(e2_nat_seen_g10, e2_scr_seen_g10),
        "unseen_g10_nat_vs_static": _paired_tests(e2_nat_unseen_g10, e2_sta_unseen_g10),
        "unseen_g10_nat_vs_scrambled": _paired_tests(e2_nat_unseen_g10, e2_scr_unseen_g10),
        "dim0_super_g10_nat_vs_scrambled": _paired_tests(e2_nat_d0s_g10, e2_scr_d0s_g10),
        "dim0_sub_g10_nat_vs_scrambled": _paired_tests(e2_nat_d0sub_g10, e2_scr_d0sub_g10),
        "dim2_g10_nat_vs_scrambled": _paired_tests(e2_nat_d2_g10, e2_scr_d2_g10),
        "uncond_radical_swap_nat_vs_scrambled": _paired_tests(e2_nat_uncond_swap, e2_scr_uncond_swap),
        "kept_dim2_nat_vs_chance25": _paired_tests(e2_nat_kept_d2, [0.25] * len(e2_nat_kept_d2)),
        "3v_same_nat_full_vs_pic_3dim": _paired_tests([x["full_3dim"] for x in e2_3v_same_nat], [x["pic_3dim"] for x in e2_3v_same_nat]),
        "3v_same_nat_full_vs_str_3dim": _paired_tests([x["full_3dim"] for x in e2_3v_same_nat], [x["str_3dim"] for x in e2_3v_same_nat]),
        "3v_same_nat_full_vs_max_single_3dim": _paired_tests([x["full_3dim"] for x in e2_3v_same_nat], [x["max_single_3dim"] for x in e2_3v_same_nat]),
        "3v_same_nat_pic_vs_str_dim0_super": _paired_tests([x["pic_dim0_super"] for x in e2_3v_same_nat], [x["str_dim0_super"] for x in e2_3v_same_nat]),
        "3v_same_nat_str_vs_pic_dim2": _paired_tests([x["str_dim2"] for x in e2_3v_same_nat], [x["pic_dim2"] for x in e2_3v_same_nat]),
        "3v_out_nat_full_vs_pic_3dim": _paired_tests([x["full_3dim"] for x in e2_3v_out_nat], [x["pic_3dim"] for x in e2_3v_out_nat]),
        "3v_out_nat_full_vs_str_3dim": _paired_tests([x["full_3dim"] for x in e2_3v_out_nat], [x["str_3dim"] for x in e2_3v_out_nat]),
        "3v_out_nat_pic_vs_str_dim0_super": _paired_tests([x["pic_dim0_super"] for x in e2_3v_out_nat], [x["str_dim0_super"] for x in e2_3v_out_nat]),
        "3v_out_nat_str_vs_pic_dim2": _paired_tests([x["str_dim2"] for x in e2_3v_out_nat], [x["pic_dim2"] for x in e2_3v_out_nat]),
    }
    e2_secondary_holm = _holm_bonferroni({k: v["wilcoxon_p_raw"] for k, v in e2_secondary_tests.items()})

    def _e2_stratum_stats(keys_sub: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
        if not keys_sub:
            return {}
        out_s: Dict[str, Any] = {"n_cells": len(keys_sub)}
        for arm_name, arm_map in (("natural_128", e2_nat), ("static_64", e2_sta), ("scrambled_128", e2_scr)):
            cs = [arm_map[k]["radical_swap_novel_chimera"]["cond_switched_to_donor_super"] for k in keys_sub if arm_map[k]["radical_swap_novel_chimera"]["cond_switched_to_donor_super"] is not None]
            cs_nat = [arm_map[k]["radical_swap_novel_chimera"].get("cond_switched_to_donor_natural_super") for k in keys_sub if arm_map[k]["radical_swap_novel_chimera"].get("cond_switched_to_donor_natural_super") is not None]
            kd2 = [arm_map[k]["radical_swap_novel_chimera"]["kept_orig_tx_rate"] for k in keys_sub if arm_map[k]["radical_swap_novel_chimera"]["kept_orig_tx_rate"] is not None]
            tvs = [v for k in keys_sub for v in [_extract_three_view_same_family_unit(arm_map[k])] if v is not None]
            out_s[arm_name] = {
                "seen_g10": _mean([arm_map[k]["gen_summaries"]["gen_10"]["mean_3dim_acc"] for k in keys_sub]),
                "unseen_g10": _mean([arm_map[k]["unseen_summaries"]["gen_10"]["mean_3dim_acc"] for k in keys_sub]),
                "dim0_super_g10": _mean([arm_map[k]["gen_summaries"]["gen_10"]["dim0_super_acc"] for k in keys_sub]),
                "dim0_sub_g10": _mean([arm_map[k]["gen_summaries"]["gen_10"]["dim0_acc"] for k in keys_sub]),
                "dim2_g10": _mean([arm_map[k]["gen_summaries"]["gen_10"]["dim2_acc"] for k in keys_sub]),
                "hybrid_rate_g10": _mean([arm_map[k]["gen_summaries"]["gen_10"]["hybrid_msg_rate"] for k in keys_sub]),
                "cond_swap": _mean(cs),
                "cond_swap_natural_super": _mean(cs_nat),
                "n_cond_total": int(sum(arm_map[k]["radical_swap_novel_chimera"]["n_cond_unswapped_correct"] for k in keys_sub)),
                "kept_dim2": _mean(kd2),
                "3v_same_full_3dim": _mean([x["full_3dim"] for x in tvs]),
                "3v_same_pic_dim0_super": _mean([x["pic_dim0_super"] for x in tvs]),
                "3v_same_str_dim2": _mean([x["str_dim2"] for x in tvs]),
            }
        return out_s

    e2_by_model = {mk: _e2_stratum_stats([k for k in e2_keys if k[0] == mk]) for mk in cfg.MODEL_ORDER if any(k[0] == mk for k in e2_keys)}
    e2_by_sphere = {sp: _e2_stratum_stats([k for k in e2_keys if k[1] == sp]) for sp in cfg.SPHERE_ORDER if any(k[1] == sp for k in e2_keys)}

    # 4. Epoch III Summary (16 truly independent disjoint sister pairs + Four-Baseline Rule #2 directional & pre-contact baselines)
    e3_sym = {(d["model_key"], d["sphere"]): d for d in e3.values() if d["contact_arm"] == "symmetric_trade"}
    e3_asy = {(d["model_key"], d["sphere"]): d for d in e3.values() if d["contact_arm"] == "asymmetric_borrowing"}
    e3_str = {(d["model_key"], d["sphere"]): d for d in e3.values() if d["contact_arm"] == "strings_only_contact"}
    e3_nul = {(d["model_key"], d["sphere"]): d for d in e3.values() if d["contact_arm"] == "scrambled_donor_null"}
    e3_keys = sorted(set(e3_sym.keys()) & set(e3_asy.keys()) & set(e3_str.keys()))

    e3_sym_g7_bridge = [0.5 * (e3_sym[k]["gen7_zero_shot_bridge"]["a_to_b_3dim"] + e3_sym[k]["gen7_zero_shot_bridge"]["b_to_a_3dim"]) for k in e3_keys]
    e3_str_g7_bridge = [0.5 * (e3_str[k]["gen7_zero_shot_bridge"]["a_to_b_3dim"] + e3_str[k]["gen7_zero_shot_bridge"]["b_to_a_3dim"]) for k in e3_keys]
    e3_sym_g10_recomb = [e3_sym[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in e3_keys]
    e3_str_g10_recomb = [e3_str[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in e3_keys]
    e3_sym_g10_a2b = [e3_sym[k]["gen10_unseen_recomb"]["a_to_b_8"]["mean_3dim_acc"] for k in e3_keys]
    e3_str_g10_a2b = [e3_str[k]["gen10_unseen_recomb"]["a_to_b_8"]["mean_3dim_acc"] for k in e3_keys]
    e3_sym_g10_b2a = [e3_sym[k]["gen10_unseen_recomb"]["b_to_a_8"]["mean_3dim_acc"] for k in e3_keys]
    e3_str_g10_b2a = [e3_str[k]["gen10_unseen_recomb"]["b_to_a_8"]["mean_3dim_acc"] for k in e3_keys]
    e3_asy_dim0_g10 = [e3_asy[k]["gen10_unseen_recomb"]["all_16"]["dim0_acc"] for k in e3_keys]
    e3_asy_dim2_g10 = [e3_asy[k]["gen10_unseen_recomb"]["all_16"]["dim2_acc"] for k in e3_keys]

    # Four-Baseline Rule #2: Compare post-contact recombination against isolated Gen-6 sister baselines (pooled & directional)
    e3_iso_keys = sorted(set(e3_sym.keys()) & set(e1_open_a.keys()) & set(e1_open_b.keys()))
    e3_sym_iso_all = [e3_sym[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in e3_iso_keys]
    e3_pre_iso_mean = [
        0.5 * (e1_open_a[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"] + e1_open_b[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"])
        for k in e3_iso_keys
    ]
    e3_sym_iso_a2b = [e3_sym[k]["gen10_unseen_recomb"]["a_to_b_8"]["mean_3dim_acc"] for k in e3_iso_keys]
    e3_pre_b_unseen = [e1_open_b[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for k in e3_iso_keys]
    e3_sym_iso_b2a = [e3_sym[k]["gen10_unseen_recomb"]["b_to_a_8"]["mean_3dim_acc"] for k in e3_iso_keys]
    e3_pre_a_unseen = [e1_open_a[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for k in e3_iso_keys]

    # Paired contrast vs scrambled_donor_null (n=8 rotating cells)
    e3_nul_keys = sorted(set(e3_nul.keys()) & set(e3_asy.keys()) & set(e3_sym.keys()))
    e3_asy_vs_nul_x = [e3_asy[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in e3_nul_keys]
    e3_sym_vs_nul_x = [e3_sym[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in e3_nul_keys]
    e3_nul_recomb_y = [e3_nul[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in e3_nul_keys]

    def _e3_stratum_stats(keys_sub: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
        if not keys_sub:
            return {}
        out_s: Dict[str, Any] = {"n_pairs": len(keys_sub)}
        for arm_name, arm_map in (
            ("symmetric_trade", e3_sym),
            ("asymmetric_borrowing", e3_asy),
            ("strings_only_contact", e3_str),
        ):
            out_s[arm_name] = {
                "gen7_bridge_3dim": _mean([0.5 * (arm_map[k]["gen7_zero_shot_bridge"]["a_to_b_3dim"] + arm_map[k]["gen7_zero_shot_bridge"]["b_to_a_3dim"]) for k in keys_sub]),
                "gen10_recomb_all16": _mean([arm_map[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in keys_sub]),
                "gen10_recomb_a2b": _mean([arm_map[k]["gen10_unseen_recomb"]["a_to_b_8"]["mean_3dim_acc"] for k in keys_sub]),
                "gen10_recomb_b2a": _mean([arm_map[k]["gen10_unseen_recomb"]["b_to_a_8"]["mean_3dim_acc"] for k in keys_sub]),
                "gen10_dim0": _mean([arm_map[k]["gen10_unseen_recomb"]["all_16"]["dim0_acc"] for k in keys_sub]),
                "gen10_dim2": _mean([arm_map[k]["gen10_unseen_recomb"]["all_16"]["dim2_acc"] for k in keys_sub]),
                "donor_string_survival_rate": _mean([float(arm_map[k].get("donor_string_survival_rate", 0.0)) for k in keys_sub]),
            }
        nul_sub = [k for k in keys_sub if k in e3_nul]
        if nul_sub:
            out_s["scrambled_donor_null"] = {
                "n_pairs": len(nul_sub),
                "gen10_recomb_all16": _mean([e3_nul[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in nul_sub]),
                "donor_string_survival_rate": _mean([float(e3_nul[k].get("donor_string_survival_rate", 0.0)) for k in nul_sub]),
            }
        return out_s

    e3_by_model = {mk: _e3_stratum_stats([k for k in e3_keys if k[0] == mk]) for mk in cfg.MODEL_ORDER if any(k[0] == mk for k in e3_keys)}
    e3_by_sphere = {sp: _e3_stratum_stats([k for k in e3_keys if k[1] == sp]) for sp in cfg.SPHERE_ORDER if any(k[1] == sp for k in e3_keys)}

    # Deterministic Epoch-III secondary mechanistic contrasts (Gen-7 by-dim Rosetta bridge, trajectories, 3-view same-family & outsider, expressive vs collapsed sketch subgroups)
    e3_sym_g7_d0 = [0.5 * (e3_sym[k]["gen7_zero_shot_bridge"]["a_to_b_dim0"] + e3_sym[k]["gen7_zero_shot_bridge"]["b_to_a_dim0"]) for k in e3_keys]
    e3_str_g7_d0 = [0.5 * (e3_str[k]["gen7_zero_shot_bridge"]["a_to_b_dim0"] + e3_str[k]["gen7_zero_shot_bridge"]["b_to_a_dim0"]) for k in e3_keys]
    e3_sym_g7_d2 = [0.5 * (e3_sym[k]["gen7_zero_shot_bridge"]["a_to_b_dim2"] + e3_sym[k]["gen7_zero_shot_bridge"]["b_to_a_dim2"]) for k in e3_keys]
    e3_str_g7_d2 = [0.5 * (e3_str[k]["gen7_zero_shot_bridge"]["a_to_b_dim2"] + e3_str[k]["gen7_zero_shot_bridge"]["b_to_a_dim2"]) for k in e3_keys]
    e3_asy_surv = [float(e3_asy[k].get("donor_string_survival_rate", 0.0)) for k in e3_keys]
    e3_sym_surv = [float(e3_sym[k].get("donor_string_survival_rate", 0.0)) for k in e3_keys]
    e3_str_surv = [float(e3_str[k].get("donor_string_survival_rate", 0.0)) for k in e3_keys]

    e3_3v_same_by_arm: Dict[str, List[Dict[str, float]]] = {}
    e3_3v_out_by_arm: Dict[str, List[Dict[str, float]]] = {}
    for arm_name, arm_map, klist in (
        ("symmetric_trade", e3_sym, e3_keys),
        ("asymmetric_borrowing", e3_asy, e3_keys),
        ("strings_only_contact", e3_str, e3_keys),
        ("scrambled_donor_null", e3_nul, e3_nul_keys),
    ):
        e3_3v_same_by_arm[arm_name] = [
            v for k in klist for v in [_extract_three_view_same_family_unit(arm_map[k], require_hybrid=False)] if v is not None
        ]
        e3_3v_out_by_arm[arm_name] = [
            v for k in klist for v in [_extract_three_view_outsider_unit(outsiders_by_unit.get(arm_map[k]["unit_id"], []), require_hybrid=False)] if v is not None
        ]

    e3_trajectories: Dict[str, Dict[str, Dict[str, float]]] = {}
    for arm_name, arm_map, klist in (
        ("symmetric_trade", e3_sym, e3_keys),
        ("asymmetric_borrowing", e3_asy, e3_keys),
        ("strings_only_contact", e3_str, e3_keys),
        ("scrambled_donor_null", e3_nul, e3_nul_keys),
    ):
        if not klist:
            continue
        e3_trajectories[arm_name] = {}
        for g in (7, 8, 9, 10):
            gk = f"gen_{g}"
            e3_trajectories[arm_name][gk] = {
                "mean_3dim_acc": _mean([arm_map[k]["gen_summaries"][gk]["mean_3dim_acc"] for k in klist]),
                "dim0_acc": _mean([arm_map[k]["gen_summaries"][gk]["dim0_acc"] for k in klist]),
                "dim2_acc": _mean([arm_map[k]["gen_summaries"][gk]["dim2_acc"] for k in klist]),
            }

    s3_sym = e3_3v_same_by_arm["symmetric_trade"]
    s3_asy = e3_3v_same_by_arm["asymmetric_borrowing"]
    s3_str = e3_3v_same_by_arm["strings_only_contact"]
    o3_sym = e3_3v_out_by_arm["symmetric_trade"]
    e3_sym_g10_d0 = [e3_sym[k]["gen10_unseen_recomb"]["all_16"]["dim0_acc"] for k in e3_keys]
    e3_str_g10_d0 = [e3_str[k]["gen10_unseen_recomb"]["all_16"]["dim0_acc"] for k in e3_keys]
    e3_sym_g10_d2 = [e3_sym[k]["gen10_unseen_recomb"]["all_16"]["dim2_acc"] for k in e3_keys]
    e3_str_g10_d2 = [e3_str[k]["gen10_unseen_recomb"]["all_16"]["dim2_acc"] for k in e3_keys]
    e3_secondary_tests = {
        "gen7_bridge_dim0_sym_vs_str": _paired_tests(e3_sym_g7_d0, e3_str_g7_d0),
        "gen7_bridge_dim2_sym_vs_str": _paired_tests(e3_sym_g7_d2, e3_str_g7_d2),
        "gen10_unseen_recomb_dim0_sym_vs_str": _paired_tests(e3_sym_g10_d0, e3_str_g10_d0),
        "gen10_unseen_recomb_dim2_sym_vs_str": _paired_tests(e3_sym_g10_d2, e3_str_g10_d2),
        "gen10_3v_same_sym_full_vs_pic": _paired_tests([x["full_3dim"] for x in s3_sym], [x["pic_3dim"] for x in s3_sym]),
        "gen10_3v_same_sym_full_vs_str": _paired_tests([x["full_3dim"] for x in s3_sym], [x["str_3dim"] for x in s3_sym]),
        "gen10_3v_same_sym_pic_vs_str_dim0": _paired_tests([x["pic_dim0_super"] for x in s3_sym], [x["str_dim0_super"] for x in s3_sym]),
        "gen10_3v_same_sym_str_vs_pic_dim2": _paired_tests([x["str_dim2"] for x in s3_sym], [x["pic_dim2"] for x in s3_sym]),
        "gen10_3v_same_asy_pic_vs_str_dim0": _paired_tests([x["pic_dim0_super"] for x in s3_asy], [x["str_dim0_super"] for x in s3_asy]),
        "gen10_3v_same_asy_str_vs_pic_dim2": _paired_tests([x["str_dim2"] for x in s3_asy], [x["pic_dim2"] for x in s3_asy]),
        "gen10_3v_out_sym_pic_vs_str_dim0": _paired_tests([x["pic_dim0_super"] for x in o3_sym], [x["str_dim0_super"] for x in o3_sym]),
        "gen10_3v_out_sym_str_vs_pic_dim2": _paired_tests([x["str_dim2"] for x in o3_sym], [x["pic_dim2"] for x in o3_sym]),
        "donor_survival_asy_vs_sym": _paired_tests(e3_asy_surv, e3_sym_surv),
        "donor_survival_asy_vs_str": _paired_tests(e3_asy_surv, e3_str_surv),
    }
    e3_secondary_holm = _holm_bonferroni({k: v["wilcoxon_p_raw"] for k, v in e3_secondary_tests.items()})

    def _e3_subgroup_stats(models_set: Sequence[str]) -> Dict[str, Any]:
        subk = [k for k in e3_keys if k[0] in models_set]
        if not subk:
            return {}
        iso_sub = [k for k in e3_iso_keys if k[0] in models_set]
        return {
            "n_pairs": len(subk),
            "models": list(models_set),
            "gen7_bridge_sym_vs_str": _paired_tests(
                [0.5 * (e3_sym[k]["gen7_zero_shot_bridge"]["a_to_b_3dim"] + e3_sym[k]["gen7_zero_shot_bridge"]["b_to_a_3dim"]) for k in subk],
                [0.5 * (e3_str[k]["gen7_zero_shot_bridge"]["a_to_b_3dim"] + e3_str[k]["gen7_zero_shot_bridge"]["b_to_a_3dim"]) for k in subk],
            ),
            "gen10_recomb_sym_vs_str": _paired_tests(
                [e3_sym[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in subk],
                [e3_str[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in subk],
            ),
            "gen10_recomb_asy_vs_str": _paired_tests(
                [e3_asy[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in subk],
                [e3_str[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in subk],
            ),
            "sym_g10_vs_isolated_gen6_mean": _paired_tests(
                [e3_sym[k]["gen10_unseen_recomb"]["all_16"]["mean_3dim_acc"] for k in iso_sub],
                [0.5 * (e1_open_a[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"] + e1_open_b[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"]) for k in iso_sub],
            ),
        }

    e3_subgroups = {
        "expressive_sketch_encoders": _e3_subgroup_stats(("gemma4_31b", "qwen38_27b")),
        "collapsed_sketch_encoders": _e3_subgroup_stats(("mistral32_24b", "muse_30b")),
    }

    # Compute structured epoch test blocks + Holm-Bonferroni family-wise adjusted Wilcoxon p-values
    e1_tests = {
        "seen_g6_vs_g0": _paired_tests(e1_g6_seen, e1_g0_seen),
        "unseen_g6_vs_g0": _paired_tests(e1_g6_unseen, e1_g0_unseen),
        "zipf_high_vs_low_str_share": _paired_tests(e1_zipf_high_str, e1_zipf_low_str),
        "osmelak_real_vs_scrambled": _paired_tests(e1_osm_real, e1_osm_perm),
        "open_vs_closed_outsider_full": {**_paired_tests(oc_open_out, oc_closed_out), "n_missing": oc_missing},
        "open_vs_closed_outsider_full_net_g0": _paired_tests(oc_open_net_g0, oc_closed_net_g0),
        "open_mean_vs_prior_seen_g6": _paired_tests(pr_open_seen_g6, pr_prior_seen_g6),
        "open_mean_vs_prior_unseen_g6": _paired_tests(pr_open_unseen_g6, pr_prior_unseen_g6),
        "open_mean_vs_prior_seen_net_g0": _paired_tests(pr_open_seen_net, pr_prior_seen_net),
        "open_mean_vs_prior_unseen_net_g0": _paired_tests(pr_open_unseen_net, pr_prior_unseen_net),
    }
    e1_holm = _holm_bonferroni({k: v["wilcoxon_p_raw"] for k, v in e1_tests.items()})

    e2_tests = {
        "hybrid_rate_nat_vs_static": _paired_tests(e2_nat_hyb, e2_sta_hyb),
        "hybrid_rate_nat_vs_scrambled": _paired_tests(e2_nat_hyb, e2_scr_hyb),
        "cond_radical_swap_nat_vs_scrambled": {**_paired_tests(e2_nat_cond_swap, e2_scr_cond_swap), "n_missing": e2_cond_missing},
        "cond_radical_swap_natural_super_nat_vs_scrambled": {**_paired_tests(e2_nat_cond_nat_swap, e2_scr_cond_nat_swap), "n_missing": e2_cond_nat_missing},
    }
    e2_holm = _holm_bonferroni({k: v["wilcoxon_p_raw"] for k, v in e2_tests.items()})

    e3_tests = {
        "gen7_rosetta_bridge_sym_vs_str": _paired_tests(e3_sym_g7_bridge, e3_str_g7_bridge),
        "gen10_unseen_recomb_sym_vs_str": _paired_tests(e3_sym_g10_recomb, e3_str_g10_recomb),
        "gen10_unseen_recomb_a_to_b_sym_vs_str": _paired_tests(e3_sym_g10_a2b, e3_str_g10_a2b),
        "gen10_unseen_recomb_b_to_a_sym_vs_str": _paired_tests(e3_sym_g10_b2a, e3_str_g10_b2a),
        "asymmetric_borrow_dim0_vs_dim2": _paired_tests(e3_asy_dim0_g10, e3_asy_dim2_g10),
        "asymmetric_vs_scrambled_donor_null_recomb": _paired_tests(e3_asy_vs_nul_x, e3_nul_recomb_y),
        "symmetric_vs_scrambled_donor_null_recomb": _paired_tests(e3_sym_vs_nul_x, e3_nul_recomb_y),
    }
    e3_holm = _holm_bonferroni({k: v["wilcoxon_p_raw"] for k, v in e3_tests.items()})

    summary = {
        "protocol_version": "route2_v18_stage1_master",
        "utc_aggregated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results_dir": str(results_dir),
        "wave1_only_snapshot": bool(wave1_only),
        "wave2_only_snapshot": bool(wave2_only),
        "call_accounting": {
            "expected_total_nominal": cfg.EXPECTED_STAGE1_TOTAL_NOMINAL,
            "completed_total_nominal": total_nominal_completed,
            "exact_budget_match": (total_nominal_completed == cfg.EXPECTED_STAGE1_TOTAL_NOMINAL),
            "fc_units": len(fc), "fc_nominal": nominal_fc,
            "e1_units": len(e1), "e1_inline_nominal": nominal_e1_in,
            "prior_units": len(prior), "prior_inline_nominal": nominal_prior_in,
            "e2_units": len(e2), "e2_inline_nominal": nominal_e2_in,
            "e3_units": len(e3), "e3_inline_nominal": nominal_e3_in,
            "outsider_reads_completed": nominal_outsiders_done,
        },
        "module_FC_first_contact": {
            "n_cells": len(fc),
            "pic_dim0_vs_dim2": _paired_tests(fc_pic_d0, fc_pic_d2),
            "string_only_3dim_mean": _mean(fc_str_3d),
            "hybrid_3dim_mean": _mean(fc_hyb_3d),
            "by_model": fc_by_model,
            "by_sphere": fc_by_sphere,
        },
        "epoch1_genesis": {
            "n_open_lineages": len(e1_open),
            "n_prior_chains": len(prior),
            **e1_tests,
            "holm_adjusted_wilcoxon_p": e1_holm,
            "zipf_high_vs_low_mean_cost": _paired_tests(e1_zipf_high_cost, e1_zipf_low_cost),
            "open_A_vs_closed_C_archive_contrasts": {
                **oc_archive_tests,
                "holm_adjusted_wilcoxon_p": oc_archive_holm,
            },
            "prior_intra_chain_unseen_g6_vs_g0": _paired_tests(
                [prior_by_key[k]["unseen_summaries"]["gen_6"]["mean_3dim_acc"] for k in pr_keys],
                [prior_by_key[k]["unseen_summaries"]["gen_0"]["mean_3dim_acc"] for k in pr_keys],
            ),
            "by_model": e1_by_model,
            "by_sphere": e1_by_sphere,
            "cross_sphere_friedman_p": friedman_p,
            "cross_sphere_friedman_model_mean_p": friedman_model_mean_p,
        },
        "epoch2_expansion": {
            "n_paired_cells": len(e2_keys),
            **e2_tests,
            "holm_adjusted_wilcoxon_p": e2_holm,
            "nat_radical_swap_kept_dim2_mean": _mean(e2_nat_kept_d2),
            "static_radical_swap_kept_dim2_mean": _mean(e2_sta_kept_d2),
            "scrambled_radical_swap_kept_dim2_mean": _mean(e2_scr_kept_d2),
            "static_cond_radical_swap_mean": _mean(e2_sta_cond_swap),
            "secondary_contrasts": {
                **e2_secondary_tests,
                "holm_adjusted_wilcoxon_p": e2_secondary_holm,
            },
            "three_view_same_family_arm_means": {
                arm_name: {
                    "n_units": len(vals),
                    "full_3dim": _mean([x["full_3dim"] for x in vals]),
                    "pic_3dim": _mean([x["pic_3dim"] for x in vals]),
                    "str_3dim": _mean([x["str_3dim"] for x in vals]),
                    "max_single_3dim": _mean([x["max_single_3dim"] for x in vals]),
                    "pic_dim0_super": _mean([x["pic_dim0_super"] for x in vals]),
                    "str_dim0_super": _mean([x["str_dim0_super"] for x in vals]),
                    "pic_dim2": _mean([x["pic_dim2"] for x in vals]),
                    "str_dim2": _mean([x["str_dim2"] for x in vals]),
                }
                for arm_name, vals in e2_3v_same_all_arms.items()
            },
            "by_model": e2_by_model,
            "by_sphere": e2_by_sphere,
        },
        "epoch3_contact": {
            "n_disjoint_pairs": len(e3_keys),
            "n_scrambled_donor_nulls": len(e3_nul),
            **e3_tests,
            "holm_adjusted_wilcoxon_p": e3_holm,
            "sym_g10_vs_isolated_gen6_baseline": {
                "all_16_vs_sister_mean_gen6": _paired_tests(e3_sym_iso_all, e3_pre_iso_mean),
                "a_to_b_vs_receiver_B_gen6": _paired_tests(e3_sym_iso_a2b, e3_pre_b_unseen),
                "b_to_a_vs_receiver_A_gen6": _paired_tests(e3_sym_iso_b2a, e3_pre_a_unseen),
            },
            "secondary_contrasts": {
                **e3_secondary_tests,
                "holm_adjusted_wilcoxon_p": e3_secondary_holm,
            },
            "contact_trajectories_g7_to_g10": e3_trajectories,
            "three_view_same_family_arm_means": {
                arm_name: {
                    "n_units": len(vals),
                    "full_3dim": _mean([x["full_3dim"] for x in vals]),
                    "pic_3dim": _mean([x["pic_3dim"] for x in vals]),
                    "str_3dim": _mean([x["str_3dim"] for x in vals]),
                    "full_dim0": _mean([x["full_dim0_super"] for x in vals]),
                    "pic_dim0": _mean([x["pic_dim0_super"] for x in vals]),
                    "str_dim0": _mean([x["str_dim0_super"] for x in vals]),
                    "full_dim2": _mean([x["full_dim2"] for x in vals]),
                    "pic_dim2": _mean([x["pic_dim2"] for x in vals]),
                    "str_dim2": _mean([x["str_dim2"] for x in vals]),
                }
                for arm_name, vals in e3_3v_same_by_arm.items()
                if vals
            },
            "three_view_outsider_arm_means": {
                arm_name: {
                    "n_units": len(vals),
                    "full_3dim": _mean([x["full_3dim"] for x in vals]),
                    "pic_3dim": _mean([x["pic_3dim"] for x in vals]),
                    "str_3dim": _mean([x["str_3dim"] for x in vals]),
                    "full_dim0": _mean([x["full_dim0_super"] for x in vals]),
                    "pic_dim0": _mean([x["pic_dim0_super"] for x in vals]),
                    "str_dim0": _mean([x["str_dim0_super"] for x in vals]),
                    "full_dim2": _mean([x["full_dim2"] for x in vals]),
                    "pic_dim2": _mean([x["pic_dim2"] for x in vals]),
                    "str_dim2": _mean([x["str_dim2"] for x in vals]),
                }
                for arm_name, vals in e3_3v_out_by_arm.items()
                if vals
            },
            "expressive_vs_collapsed_sketch_subgroups": e3_subgroups,
            "by_model": e3_by_model,
            "by_sphere": e3_by_sphere,
        },
    }
    cfg.assert_no_nan(summary, "stage1_summary")
    out_p = out_path if out_path is not None else (results_dir / "stage1_master_summary.json")
    cfg.atomic_write_json(out_p, summary)

    if write_macros and summary["call_accounting"]["exact_budget_match"]:
        src_sha = cfg.sha256_file(out_p)[:16]
        macros_p = cfg._PROJECT_ROOT / "manuscript" / "macros_v18_stage1_frozen.tex"
        macros_p.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"% Auto-generated from {out_p.name} (sha256={src_sha}, utc={summary['utc_aggregated']})",
            "% ZERO hand-typed numbers; every macro maps 1:1 to stage1_master_summary.json.",
            f"\\newcommand{{\\StageOneNominalCalls}}{{{summary['call_accounting']['completed_total_nominal']:,}}} % src: stage1_master_summary.json::call_accounting.completed_total_nominal",
            f"\\newcommand{{\\FCPicDimZero}}{{{summary['module_FC_first_contact']['pic_dim0_vs_dim2']['mean_x']*100:.1f}\\%}} % src: stage1_master_summary.json::module_FC_first_contact.pic_dim0_vs_dim2.mean_x",
            f"\\newcommand{{\\FCPicDimTwo}}{{{summary['module_FC_first_contact']['pic_dim0_vs_dim2']['mean_y']*100:.1f}\\%}} % src: stage1_master_summary.json::module_FC_first_contact.pic_dim0_vs_dim2.mean_y",
            f"\\newcommand{{\\EOneSeenGainPP}}{{{summary['epoch1_genesis']['seen_g6_vs_g0']['mean_diff']*100:+.1f}}} % src: stage1_master_summary.json::epoch1_genesis.seen_g6_vs_g0.mean_diff",
            f"\\newcommand{{\\EOneOsmelakDeltaPP}}{{{summary['epoch1_genesis']['osmelak_real_vs_scrambled']['mean_diff']*100:+.1f}}} % src: stage1_master_summary.json::epoch1_genesis.osmelak_real_vs_scrambled.mean_diff",
            f"\\newcommand{{\\ETwoCondSwapNat}}{{{summary['epoch2_expansion']['cond_radical_swap_nat_vs_scrambled']['mean_x']*100:.1f}\\%}} % src: stage1_master_summary.json::epoch2_expansion.cond_radical_swap_nat_vs_scrambled.mean_x",
            f"\\newcommand{{\\EThreeBridgeSym}}{{{summary['epoch3_contact']['gen7_rosetta_bridge_sym_vs_str']['mean_x']*100:.1f}\\%}} % src: stage1_master_summary.json::epoch3_contact.gen7_rosetta_bridge_sym_vs_str.mean_x",
            f"\\newcommand{{\\EThreeRecombSym}}{{{summary['epoch3_contact']['gen10_unseen_recomb_sym_vs_str']['mean_x']*100:.1f}\\%}} % src: stage1_master_summary.json::epoch3_contact.gen10_unseen_recomb_sym_vs_str.mean_x",
            f"\\newcommand{{\\EThreeRecombStr}}{{{summary['epoch3_contact']['gen10_unseen_recomb_sym_vs_str']['mean_y']*100:.1f}\\%}} % src: stage1_master_summary.json::epoch3_contact.gen10_unseen_recomb_sym_vs_str.mean_y",
        ]
        tmp_m = macros_p.with_name(macros_p.name + ".tmp")
        with tmp_m.open("w", encoding="utf-8") as fm:
            fm.write("\n".join(lines) + "\n")
            fm.flush()
            os.fsync(fm.fileno())
        os.replace(str(tmp_m), str(macros_p))

    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write-macros", action="store_true")
    ap.add_argument("--wave1-only", action="store_true")
    ap.add_argument("--wave2-only", action="store_true")
    ap.add_argument("--out-path", type=str, default=None)
    args = ap.parse_args()
    rdir = cfg.DRY_RUN_DIR if args.dry_run else cfg.RESULTS_DIR
    out_p = Path(args.out_path) if args.out_path else None
    s = aggregate_stage1(
        rdir,
        write_macros=args.write_macros,
        wave1_only=args.wave1_only,
        wave2_only=args.wave2_only,
        out_path=out_p,
    )
    print(json.dumps(s, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
