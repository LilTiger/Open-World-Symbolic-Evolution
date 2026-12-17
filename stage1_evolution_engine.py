#!/usr/bin/env python3
"""
Route 2 v18 Stage-1 Core Evolution Engine (Exact 69,504 Nominal Calls).

Implements:
- Module FC: First-Contact 4-Sphere 3-Channel Baseline (16 cells x 96 = 1,536 calls)
- Module E1: Epoch I 4-Sphere Main Grid (48 lineages x 608 = 29,184 calls; 32 Open + 16 Closed)
  with 12 individual agents, exact 50/33/17 Zipfian sampling, 24-record stratified anti-forgetting
  & anti-generic-X (Chamfer >= 0.03) archive, Gens 0/3/6 unseen holdouts, Gens 0/6 K=3 3-View,
  and Gen 6 Osmelak pure-form permutation learnability probe.
- Module E1-Prior: Transmission-Only Prior Chains (8 chains x 504 = 4,032 calls; Griffiths & Kalish 2007)
- Module E2: Epoch II Open-World Expansion (48 branches x 360 = 17,280 calls; natural_128 / static_64 /
  scrambled_128), unified 0..3 score, K=3 3-View, and Novel-Chimera Counterfactual Radical-Swap Probe
  (with unswapped baseline reads + strict conditional flip rate given unswapped_orig_super == 1).
- Module E3: Epoch III 16 Statistically Independent Disjoint Sister Pairs (56 branches x 312 = 17,472 calls;
  symmetric_trade / asymmetric_borrowing / strings_only_contact + 8 scrambled_donor_nulls), Gen-7
  zero-shot Rosetta Bridge, Gen-10 directional unseen recombinations (A->B, B->A vs 0.5*(A+B)), and K=3 3-View.
- Deferred Heterogeneous-ViT Outsider Evaluator (zero archive, zero Gemma<->Qwen ViT pairing).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = Path(__file__).resolve().parent
_ENGINE_DIR = Path(__file__).resolve().parent
_V15_DIR = Path(__file__).resolve().parent
_STAGE0A_DIR = Path(__file__).resolve().parent
_STAGE0B_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_ENGINE_DIR), str(_V15_DIR), str(_STAGE0A_DIR), str(_STAGE0B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import clay_tablet_schema as cts  # noqa: E402
import dual_channel_schema as dcs  # noqa: E402
import lifeworld_4spheres as lw  # noqa: E402
import prompts_and_runner as pr18  # noqa: E402
import stage1_config as cfg  # noqa: E402


def _safe_mean(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    m = float(np.mean(vals))
    assert not math.isnan(m) and not math.isinf(m)
    return round(m, 4)


def _safe_mean_or_none(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    m = float(np.mean(vals))
    assert not math.isnan(m) and not math.isinf(m)
    return round(m, 4)


def _natural_super(dim0_val: str) -> str:
    return str(dim0_val).split("_")[0]


def _deterministic_derangement(items: Sequence[Any], seed: int) -> List[Any]:
    n = len(items)
    if n <= 1:
        return list(items)
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    for _ in range(100):
        perm = rng.permutation(n)
        if not np.any(perm == idx):
            return [items[int(i)] for i in perm]
    return list(items[1:]) + [items[0]]


# ---------------- 1. Single Communication Turn (Unified 0..3 Score + Prefix Cache Scope) ----------------

def _is_super_match(pred: Optional[str], true_super: str, sub_to_super: Optional[Dict[str, str]] = None) -> int:
    if pred is None:
        return 0
    if sub_to_super is not None:
        return int(sub_to_super.get(pred, pred) == true_super)
    return int(pred == true_super or pred.startswith(true_super + "_"))


def _execute_sender_half_s1(
    runner: Any,
    img_dir: Path,
    turn_id: str,
    state: lw.LifeworldState,
    expanded: bool,
    allowed_mode: Literal["picture_only", "string_only", "hybrid"],
    alphabet: Sequence[str],
    sender_archive: Sequence[cfg.ArchiveRecordS1] = (),
    show_perf_tag: bool = True,
    scrambled_taxon: bool = False,
    cost_weight: float = cfg.COST_WEIGHT_MAIN,
    kappa: float = cfg.KAPPA_MAIN,
    seed: int = 2027,
    jitter_seed: Optional[int] = None,
    is_dry_run: bool = False,
) -> Dict[str, Any]:
    s_prompt, s_arch_prims, s_scope = cfg.build_stage1_sender_prompt(
        state=state, expanded=expanded, allowed_mode=allowed_mode, alphabet=alphabet,
        cost_weight=cost_weight, kappa=kappa, archive=sender_archive,
        show_perf_tag=show_perf_tag, scrambled_taxon=scrambled_taxon,
    )
    s_arch_hash = cfg.archive_signature_hash(sender_archive, show_perf_tag) if sender_archive else "empty"
    s_img = (
        cfg.stitch_stage1_canvas(
            (), s_arch_prims, img_dir, f"arch_{s_arch_hash}", dry_run_skip_png=is_dry_run
        )
        if s_arch_prims else None
    )
    spec = lw.SPHERE_SPECS[state.sphere]
    d0_idx = spec.dim0_base.index(state.dim0_super) if state.dim0_super in spec.dim0_base else (
        int(state.dim0_super.split("_")[-1]) % 4 if state.dim0_super.startswith("pseudo_") else 0
    )
    rep_pen = 1.06 if runner.model_key == "qwen38_27b" else None
    s_rec = runner.call(
        call_id=f"{turn_id}_send",
        system_prompt=pr18.SYSTEM_PROMPT_V18,
        user_prompt=s_prompt,
        image_path=s_img,
        max_tokens=448,
        temperature=0.2,
        seed=seed,
        repetition_penalty=rep_pen,
        cache_scope_key=s_scope,
        meta={
            "role": "sender", "sphere": state.sphere, "expanded": expanded,
            "allowed_mode": allowed_mode, "alphabet": list(alphabet),
            "meaning_id": state.meaning_id, "dim0_idx": d0_idx,
        },
    )
    parsed_s = pr18.parse_sender_v18(
        s_rec["clean_text"], allowed_mode=allowed_mode, alphabet=alphabet, kappa=kappa,
        run_visual_gate=(not is_dry_run), jitter_seed=jitter_seed,
    )

    used_syntax_retry = False
    if (not parsed_s.parse_ok) and bool(s_rec["clean_text"].strip()):
        used_syntax_retry = True
        retry_prompt = (
            "你上一条输出未能解析为合法 JSON。请不要添加任何解释，仅将下面内容修正为唯一合法的单行紧凑 JSON 对象（包含 slots 列表）：\n"
            + s_rec["clean_text"][:1200]
        )
        s_rec2 = runner.call(
            call_id=f"{turn_id}_send_retry",
            system_prompt=pr18.SYSTEM_PROMPT_V18,
            user_prompt=retry_prompt,
            image_path=None,
            max_tokens=448,
            temperature=0.0,
            seed=seed + 99,
            repetition_penalty=rep_pen,
            cache_scope_key=None,
            meta={"role": "sender", "retry": True, "sphere": state.sphere, "allowed_mode": allowed_mode, "alphabet": list(alphabet)},
        )
        parsed_s = pr18.parse_sender_v18(
            s_rec2["clean_text"], allowed_mode=allowed_mode, alphabet=alphabet, kappa=kappa,
            run_visual_gate=(not is_dry_run), jitter_seed=jitter_seed,
        )

    pic_prims = tuple(
        cfg.tablet_spec_to_prim_dicts(sl.tablet)
        for sl in parsed_s.hybrid_msg.slots
        if sl.kind == "picture" and sl.tablet is not None
    )
    return {
        "turn_id": turn_id, "state": state, "expanded": expanded, "allowed_mode": allowed_mode,
        "cost_weight": cost_weight, "seed": seed, "parsed_s": parsed_s, "pic_prims": pic_prims,
        "used_syntax_retry": used_syntax_retry, "send_latency_sec": s_rec["latency_sec"],
    }


def _execute_receiver_half_s1(
    runner: Any,
    img_dir: Path,
    sent_bundle: Dict[str, Any],
    receiver_archive: Sequence[cfg.ArchiveRecordS1] = (),
    sub_to_super: Optional[Dict[str, str]] = None,
    is_dry_run: bool = False,
) -> Dict[str, Any]:
    turn_id = sent_bundle["turn_id"]
    state: lw.LifeworldState = sent_bundle["state"]
    expanded = sent_bundle["expanded"]
    parsed_s = sent_bundle["parsed_s"]
    pic_prims = sent_bundle["pic_prims"]
    cost_weight = sent_bundle["cost_weight"]
    seed = sent_bundle["seed"]

    r_prompt, r_arch_prims, r_scope = cfg.build_stage1_receiver_prompt(
        sphere=state.sphere, expanded=expanded,
        slot_kinds=parsed_s.slot_kinds, string_slots=parsed_s.string_slots,
        turn_id=turn_id, archive=receiver_archive,
        has_incoming_pictures=len(parsed_s.rendered_pictures) > 0,
    )
    r_stem = f"{turn_id}_recv" if parsed_s.rendered_pictures else f"arch_{cfg.archive_signature_hash(receiver_archive, show_perf=False)}"
    r_img = (
        cfg.stitch_stage1_canvas(
            parsed_s.rendered_pictures, r_arch_prims, img_dir, r_stem, dry_run_skip_png=is_dry_run
        )
        if (parsed_s.rendered_pictures or r_arch_prims) else None
    )
    r_rec = runner.call(
        call_id=f"{turn_id}_recv",
        system_prompt=pr18.SYSTEM_PROMPT_V18,
        user_prompt=r_prompt,
        image_path=r_img,
        max_tokens=128,
        temperature=0.0,
        seed=seed + 1,
        cache_scope_key=r_scope if not parsed_s.rendered_pictures else None,
        meta={"role": "receiver", "sphere": state.sphere, "expanded": expanded, "meaning_id": state.meaning_id},
    )
    parsed_r = pr18.parse_receiver_v18(r_rec["clean_text"], sphere=state.sphere, expanded=expanded, mini=False)

    c0_exact = int(parsed_r["dim0"] == state.dim0_sub)
    c0_super = _is_super_match(parsed_r["dim0"], state.dim0_super, sub_to_super=sub_to_super)
    d0_pts = 1.0 if c0_exact else (0.5 if (expanded and c0_super) else 0.0)
    c1 = int(parsed_r["dim1"] == state.dim1_val)
    c2 = int(parsed_r["dim2"] == state.dim2_val)
    score_dims = d0_pts + float(c1) + float(c2)
    correct_dims_int = c0_exact + c1 + c2
    nonempty = (parsed_s.n_picture_slots + parsed_s.n_string_slots) > 0

    if (not parsed_s.parse_ok) or (not nonempty) or parsed_s.anti_cheat_fail:
        payoff = -0.5
    else:
        payoff = round(score_dims - cost_weight * parsed_s.message_cost, 4)

    return {
        "turn_id": turn_id,
        "sphere": state.sphere,
        "meaning_id": state.meaning_id,
        "dim0_super": state.dim0_super,
        "dim0_sub": state.dim0_sub,
        "dim1_val": state.dim1_val,
        "dim2_val": state.dim2_val,
        "zipf_tier": state.zipf_tier,
        "allowed_mode": sent_bundle["allowed_mode"],
        "used_syntax_retry": sent_bundle["used_syntax_retry"],
        "sender_parse_ok": parsed_s.parse_ok,
        "sender_nonempty": nonempty,
        "sender_anti_cheat_fail": parsed_s.anti_cheat_fail,
        "sender_violation_reasons": list(parsed_s.violation_reasons),
        "receiver_parse_ok": parsed_r["parse_ok"],
        "slot_kinds": list(parsed_s.slot_kinds),
        "string_slots": list(parsed_s.string_slots),
        "picture_primitives": [list(p) for p in pic_prims],
        "n_picture_slots": parsed_s.n_picture_slots,
        "n_string_slots": parsed_s.n_string_slots,
        "is_hybrid_msg": bool(parsed_s.n_picture_slots > 0 and parsed_s.n_string_slots > 0),
        "message_cost": parsed_s.message_cost,
        "pred_dim0": parsed_r["dim0"],
        "pred_dim1": parsed_r["dim1"],
        "pred_dim2": parsed_r["dim2"],
        "correct_dim0": c0_exact,
        "correct_dim0_super": c0_super,
        "correct_dim1": c1,
        "correct_dim2": c2,
        "correct_dims": correct_dims_int,
        "score_dims": score_dims,
        "payoff": payoff,
        "send_latency_sec": sent_bundle["send_latency_sec"],
        "recv_latency_sec": r_rec["latency_sec"],
    }


def execute_comm_turn_s1(
    runner: Any,
    img_dir: Path,
    turn_id: str,
    state: lw.LifeworldState,
    expanded: bool,
    allowed_mode: Literal["picture_only", "string_only", "hybrid"],
    alphabet: Sequence[str],
    sender_archive: Sequence[cfg.ArchiveRecordS1] = (),
    receiver_archive: Sequence[cfg.ArchiveRecordS1] = (),
    show_perf_tag: bool = True,
    scrambled_taxon: bool = False,
    sub_to_super: Optional[Dict[str, str]] = None,
    cost_weight: float = cfg.COST_WEIGHT_MAIN,
    kappa: float = cfg.KAPPA_MAIN,
    seed: int = 2027,
    jitter_seed: Optional[int] = None,
    is_dry_run: bool = False,
) -> Dict[str, Any]:
    sb = _execute_sender_half_s1(
        runner=runner, img_dir=img_dir, turn_id=turn_id, state=state, expanded=expanded,
        allowed_mode=allowed_mode, alphabet=alphabet, sender_archive=sender_archive,
        show_perf_tag=show_perf_tag, scrambled_taxon=scrambled_taxon,
        cost_weight=cost_weight, kappa=kappa, seed=seed, jitter_seed=jitter_seed, is_dry_run=is_dry_run,
    )
    return _execute_receiver_half_s1(
        runner=runner, img_dir=img_dir, sent_bundle=sb, receiver_archive=receiver_archive,
        sub_to_super=sub_to_super, is_dry_run=is_dry_run,
    )


def execute_batched_comm_turns_s1(
    runner: Any,
    img_dir: Path,
    turn_specs: Sequence[Dict[str, Any]],
    expanded: bool,
    allowed_mode: Literal["picture_only", "string_only", "hybrid"],
    alphabet: Sequence[str],
    show_perf_tag: bool = True,
    scrambled_taxon: bool = False,
    sub_to_super: Optional[Dict[str, str]] = None,
    is_dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """
    Batches ALL sender calls (grouped by identical sender_archive signature) BEFORE receiver calls
    within a single generation/probe block where agent memories are immutable!
    Mathematically 100% identical turn-by-turn, while unlocking consecutive PromptCacheState +
    VisionFeatureCache prefix reuse without sender<->receiver cache thrashing!
    """
    order_s = sorted(
        range(len(turn_specs)),
        key=lambda i: (cfg.archive_signature_hash(turn_specs[i]["sender_archive"], show_perf_tag), i),
    )
    sent_by_idx: Dict[int, Dict[str, Any]] = {}
    for idx in order_s:
        sp = turn_specs[idx]
        sent_by_idx[idx] = _execute_sender_half_s1(
            runner=runner, img_dir=img_dir, turn_id=sp["turn_id"], state=sp["state"],
            expanded=expanded, allowed_mode=allowed_mode, alphabet=alphabet,
            sender_archive=sp["sender_archive"], show_perf_tag=show_perf_tag,
            scrambled_taxon=scrambled_taxon, seed=sp["seed"], jitter_seed=sp["jitter_seed"],
            is_dry_run=is_dry_run,
        )
    results: List[Optional[Dict[str, Any]]] = [None] * len(turn_specs)
    for idx, sp in enumerate(turn_specs):
        results[idx] = _execute_receiver_half_s1(
            runner=runner, img_dir=img_dir, sent_bundle=sent_by_idx[idx],
            receiver_archive=sp["receiver_archive"], sub_to_super=sub_to_super, is_dry_run=is_dry_run,
        )
    return [r for r in results if r is not None]


def decode_existing_message_s1(
    runner: Any,
    img_dir: Path,
    call_id: str,
    sphere: lw.SphereKey,
    expanded: bool,
    slot_kinds: Sequence[str],
    string_slots: Sequence[str],
    picture_primitives: Sequence[Sequence[Dict[str, Any]]],
    archive: Sequence[cfg.ArchiveRecordS1],
    true_dim0_super: str,
    true_dim0_sub: str,
    true_dim1: str,
    true_dim2: str,
    seed: int,
    sub_to_super: Optional[Dict[str, str]] = None,
    role_tag: str = "receiver",
    is_dry_run: bool = False,
) -> Dict[str, Any]:
    primary_imgs = [cfg.render_prim_dicts(p, canvas_size=384, stroke_px=10) for p in picture_primitives] if (picture_primitives and not is_dry_run) else []
    has_inc_pic = len(picture_primitives) > 0
    r_prompt, r_arch_prims, r_scope = cfg.build_stage1_receiver_prompt(
        sphere=sphere, expanded=expanded, slot_kinds=slot_kinds, string_slots=string_slots,
        turn_id=call_id, archive=archive, has_incoming_pictures=has_inc_pic,
    )
    r_stem = call_id if has_inc_pic else f"arch_{cfg.archive_signature_hash(archive, show_perf=False)}"
    r_img = (
        cfg.stitch_stage1_canvas(primary_imgs, r_arch_prims, img_dir, r_stem, dry_run_skip_png=is_dry_run)
        if (has_inc_pic or r_arch_prims) else None
    )
    r_rec = runner.call(
        call_id=call_id,
        system_prompt=pr18.SYSTEM_PROMPT_V18,
        user_prompt=r_prompt,
        image_path=r_img,
        max_tokens=128,
        temperature=0.0,
        seed=seed,
        cache_scope_key=r_scope if not has_inc_pic else None,
        meta={"role": role_tag, "sphere": sphere, "expanded": expanded},
    )
    pr = pr18.parse_receiver_v18(r_rec["clean_text"], sphere=sphere, expanded=expanded, mini=False)
    c0_exact = int(pr["dim0"] == true_dim0_sub)
    c0_super = _is_super_match(pr["dim0"], true_dim0_super, sub_to_super=sub_to_super)
    c1 = int(pr["dim1"] == true_dim1)
    c2 = int(pr["dim2"] == true_dim2)
    return {
        "call_id": call_id,
        "reader_model": runner.model_key,
        "parse_ok": pr["parse_ok"],
        "pred_dim0": pr["dim0"],
        "pred_dim1": pr["dim1"],
        "pred_dim2": pr["dim2"],
        "correct_dim0": c0_exact,
        "correct_dim0_super": c0_super,
        "correct_dim1": c1,
        "correct_dim2": c2,
        "correct_dims": c0_exact + c1 + c2,
        "latency_sec": r_rec["latency_sec"],
    }


def summarize_turns_s1(turns: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(turns)
    if n == 0:
        return {"n": 0}
    ts = [t["n_picture_slots"] + t["n_string_slots"] for t in turns]
    str_sh = [(t["n_string_slots"] / float(c)) if c > 0 else 0.0 for t, c in zip(turns, ts)]
    pic_sh = [(t["n_picture_slots"] / float(c)) if c > 0 else 0.0 for t, c in zip(turns, ts)]
    return {
        "n": n,
        "dim0_acc": _safe_mean([t["correct_dim0"] for t in turns]),
        "dim0_super_acc": _safe_mean([t["correct_dim0_super"] for t in turns]),
        "dim1_acc": _safe_mean([t["correct_dim1"] for t in turns]),
        "dim2_acc": _safe_mean([t["correct_dim2"] for t in turns]),
        "mean_3dim_acc": _safe_mean([t["correct_dims"] / 3.0 for t in turns]),
        "mean_payoff": _safe_mean([t["payoff"] for t in turns]),
        "mean_cost": _safe_mean([t["message_cost"] for t in turns]),
        "string_slot_share": _safe_mean(str_sh),
        "picture_slot_share": _safe_mean(pic_sh),
        "hybrid_msg_rate": _safe_mean([int(t["is_hybrid_msg"]) for t in turns]),
        "sender_parse_rate": _safe_mean([int(t["sender_parse_ok"]) for t in turns]),
        "receiver_parse_rate": _safe_mean([int(t["receiver_parse_ok"]) for t in turns]),
        "anti_cheat_fail_rate": _safe_mean([int(t["sender_anti_cheat_fail"]) for t in turns]),
        "syntax_retry_rate": _safe_mean([int(t["used_syntax_retry"]) for t in turns]),
    }


# ---------------- 2. Stratified 24-Record Archive & Zipf 50/33/17 Sampler ----------------

def _turn_to_archive_rec(t: Dict[str, Any], source_tag: str = "self") -> cfg.ArchiveRecordS1:
    return cfg.ArchiveRecordS1(
        meaning_id=t["meaning_id"],
        dim0=t["dim0_sub"],
        dim0_super=t["dim0_super"],
        dim1=t["dim1_val"],
        dim2=t["dim2_val"],
        slot_kinds=tuple(t["slot_kinds"]),
        string_slots=tuple(t["string_slots"]),
        picture_primitives=tuple(tuple(p) for p in t["picture_primitives"]),
        payoff=float(t["payoff"]),
        cost=float(t["message_cost"]),
        correct_dims=int(t["correct_dims"]),
        zipf_tier=str(t["zipf_tier"]),
        is_legacy_epoch=False,
        source_tag=source_tag,
    )


def update_stratified_archive_s1(
    archive: Sequence[cfg.ArchiveRecordS1],
    gen_turns: Sequence[Dict[str, Any]],
    max_size: int = cfg.ARCHIVE_MAX_RECORDS,
    prior_mode: bool = False,
    is_dry_run: bool = False,
    source_tag: str = "self",
) -> List[cfg.ArchiveRecordS1]:
    """
    24-record stratified anti-forgetting cultural archive:
    - Always excludes parse failures, empty messages, and anti-cheat violations.
    - In communicative mode (prior_mode=False): excludes payoff < 0, enforces anti-generic-X
      cross-superordinate skeleton Chamfer >= 0.03, and balances High/Mid/Low Zipf tiers + all
      12 base dimension values so low-frequency items are NEVER evicted by recency!
    - In transmission-only prior_mode (Griffiths & Kalish 2007): NO communicative accuracy/payoff
      filtering; keeps up to max_size valid reproduced signals covering the generation's meanings!
    """
    if prior_mode:
        valid_new = [
            _turn_to_archive_rec(t, source_tag="prior")
            for t in gen_turns
            if t["sender_parse_ok"] and t["sender_nonempty"] and (not t["sender_anti_cheat_fail"])
        ]
        # Fallback to previous archive records only if fewer than max_size valid turns
        merged: List[cfg.ArchiveRecordS1] = list(valid_new[:max_size])
        seen_m = {r.meaning_id for r in merged}
        for r in archive:
            if len(merged) >= max_size:
                break
            if r.meaning_id not in seen_m:
                merged.append(r)
                seen_m.add(r.meaning_id)
        return merged[:max_size]

    best_by_key: Dict[Tuple[str, str], cfg.ArchiveRecordS1] = {}
    for r in archive:
        k = (r.meaning_id, r.dim0)
        prev = best_by_key.get(k)
        if prev is None or (r.correct_dims, r.payoff) > (prev.correct_dims, prev.payoff):
            best_by_key[k] = r
    rendered_cache: Dict[str, Any] = {}

    def _get_first_pic(rec_prims: Sequence[Sequence[Dict[str, Any]]]) -> Any:
        if is_dry_run or not rec_prims:
            return None
        key = json.dumps(rec_prims[0], sort_keys=True)
        if key not in rendered_cache:
            rendered_cache[key] = cfg.render_prim_dicts(rec_prims[0], canvas_size=128, stroke_px=5)
        return rendered_cache[key]

    for t in gen_turns:
        if (not t["sender_parse_ok"]) or (not t["sender_nonempty"]) or t["sender_anti_cheat_fail"] or t["payoff"] < 0:
            continue
        if t["correct_dims"] < 1 and len(best_by_key) >= 4:
            continue
        # Symmetric anti-generic-X Chamfer guard (< 0.03):
        # Exclude legacy Epoch-I records and frozen external donor templates so neither scrambled_128 nor
        # scrambled_donor_null suffers asymmetric blocking; reject ONLY when a pictograph collides across
        # >= 2 OTHER distinct non-legacy, non-donor dim0 objects (allowing 2-way radical sharing identically in all arms!).
        is_dup = False
        if (not is_dry_run) and t["picture_primitives"]:
            cand_img = _get_first_pic(t["picture_primitives"])
            colliding_other_dim0s = set()
            for prev in best_by_key.values():
                if prev.is_legacy_epoch or prev.source_tag in ("donor_A", "scrambled_donor_A"):
                    continue
                if prev.dim0 != t["dim0_sub"] and prev.picture_primitives:
                    prev_img = _get_first_pic(prev.picture_primitives)
                    if cand_img is not None and prev_img is not None:
                        if cts.chamfer_distance(cand_img, prev_img, grid=48, skeletonize=True) < 0.03:
                            colliding_other_dim0s.add(prev.dim0)
                            if len(colliding_other_dim0s) >= 2:
                                is_dup = True
                                break
        if is_dup:
            continue
        rec = _turn_to_archive_rec(t, source_tag=source_tag)
        k = (rec.meaning_id, rec.dim0)
        prev = best_by_key.get(k)
        if prev is None or (rec.correct_dims, rec.payoff) >= (prev.correct_dims, prev.payoff):
            best_by_key[k] = rec

    cands = sorted(best_by_key.values(), key=lambda r: (0 if not r.is_legacy_epoch else 1, -r.correct_dims, -r.payoff))
    selected: List[cfg.ArchiveRecordS1] = []
    remaining = list(cands)
    tier_counts = {"high": 0, "mid": 0, "low": 0}
    tier_quotas = {"high": 8, "mid": 8, "low": 8}  # Guarantees all 3 Zipf tiers stay protected!
    seen_d0: Dict[str, int] = {}
    seen_d1: Dict[str, int] = {}
    seen_d2: Dict[str, int] = {}

    while len(selected) < max_size and remaining:
        best_i = 0
        best_sc = (-999, -999, -999, -999, -999.0)
        for i, r in enumerate(remaining):
            need_tier = 1 if tier_counts.get(r.zipf_tier, 0) < tier_quotas.get(r.zipf_tier, 8) else 0
            cov = (
                (1 if seen_d0.get(r.dim0, 0) == 0 else 0)
                + (1 if seen_d1.get(r.dim1, 0) == 0 else 0)
                + (1 if seen_d2.get(r.dim2, 0) == 0 else 0)
            )
            sc = (
                1 if not r.is_legacy_epoch else 0,
                need_tier,
                cov,
                r.correct_dims,
                r.payoff,
            )
            if sc > best_sc:
                best_sc = sc
                best_i = i
        pick = remaining.pop(best_i)
        selected.append(pick)
        if pick.zipf_tier in tier_counts:
            tier_counts[pick.zipf_tier] += 1
        seen_d0[pick.dim0] = seen_d0.get(pick.dim0, 0) + 1
        seen_d1[pick.dim1] = seen_d1.get(pick.dim1, 0) + 1
        seen_d2[pick.dim2] = seen_d2.get(pick.dim2, 0) + 1
    return selected[:max_size]


def sample_zipf_batch_24(seen_states: Sequence[lw.LifeworldState], seed: int) -> List[lw.LifeworldState]:
    """Exact 50% High (12) / 33.3% Mid (8) / 16.7% Low (4) = 24 turns per generation."""
    rng = np.random.default_rng(seed)
    highs = [s for s in seen_states if s.zipf_tier == "high"]
    mids = [s for s in seen_states if s.zipf_tier == "mid"]
    lows = [s for s in seen_states if s.zipf_tier == "low"]
    p_h = [highs[int(i)] for i in rng.choice(len(highs), size=12, replace=(len(highs) < 12))]
    p_m = [mids[int(i)] for i in rng.choice(len(mids), size=8, replace=(len(mids) < 8))]
    p_l = [lows[int(i)] for i in rng.choice(len(lows), size=4, replace=(len(lows) < 4))]
    batch = p_h + p_m + p_l
    order = rng.permutation(len(batch))
    return [batch[int(i)] for i in order]


def pick_stratified_24_init(seen_states: Sequence[lw.LifeworldState], seed: int) -> List[lw.LifeworldState]:
    """24 balanced states at Gen 0 (8 High + 8 Mid + 8 Low covering all 12 base values)."""
    rng = np.random.default_rng(seed)
    out: List[lw.LifeworldState] = []
    for tier in ("high", "mid", "low"):
        pool = [s for s in seen_states if s.zipf_tier == tier]
        idx = rng.choice(len(pool), size=8, replace=(len(pool) < 8))
        out.extend(pool[int(i)] for i in idx)
    return out


def pick_16_balanced_fc_states(seen_states: Sequence[lw.LifeworldState], seed: int) -> List[lw.LifeworldState]:
    """Pick 16 balanced seen states covering each dim0 (4x), dim1 (4x), dim2 (4x) evenly."""
    rng = np.random.default_rng(seed)
    by_d0: Dict[str, List[lw.LifeworldState]] = {}
    for s in seen_states:
        by_d0.setdefault(s.dim0_super, []).append(s)
    out: List[lw.LifeworldState] = []
    for k in sorted(by_d0.keys()):
        pool = by_d0[k]
        idx = rng.choice(len(pool), size=4, replace=False)
        out.extend(pool[int(i)] for i in idx)
    return out


def pick_8_for_3view(turns: Sequence[Dict[str, Any]], prefer_hybrid: bool = False) -> List[Dict[str, Any]]:
    """Pick 8 stratified turns covering all 4 dim0_super classes (2 each), prioritizing hybrid if requested."""
    valid = [t for t in turns if t["sender_parse_ok"] and t["sender_nonempty"]]
    if prefer_hybrid:
        valid = sorted(valid, key=lambda t: (0 if t["is_hybrid_msg"] else 1, -t["correct_dims"]))
    picked: List[Dict[str, Any]] = []
    used_ids = set()
    by_d0: Dict[str, List[Dict[str, Any]]] = {}
    for t in valid:
        by_d0.setdefault(t["dim0_super"], []).append(t)
    for k in sorted(by_d0.keys()):
        for t in by_d0[k][:2]:
            if len(picked) < 8 and t["turn_id"] not in used_ids:
                picked.append(t)
                used_ids.add(t["turn_id"])
    for t in list(valid) + list(turns):
        if len(picked) >= 8:
            break
        if t["turn_id"] not in used_ids:
            picked.append(t)
            used_ids.add(t["turn_id"])
    return picked[:8]


def _run_3view_same_family_and_collect_outsiders(
    runner: Any,
    img_dir: Path,
    probe_prefix: str,
    unit_id: str,
    sphere: lw.SphereKey,
    expanded: bool,
    probed_turns: Sequence[Dict[str, Any]],
    same_family_archive: Sequence[cfg.ArchiveRecordS1],
    seed: int,
    sub_to_super: Optional[Dict[str, str]] = None,
    is_dry_run: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Runs 8 items x 3 views = 24 inline calls on fresh same-family apprentice reader (with PRE-GEN archive
    strictly excluding exact target `t["meaning_id"]` — ZERO self-leakage or rote exact-meaning lookup!),
    and returns `(rows, outsider_tasks)` so the caller commits outsider tasks ATOMICALLY inside the unit JSON!
    """
    outsiders = cfg.HETEROGENEOUS_OUTSIDERS[runner.model_key]
    rows: List[Dict[str, Any]] = []
    batch_new_tasks: List[Dict[str, Any]] = []
    for idx, t in enumerate(probed_turns):
        item_arch = [r for r in same_family_archive if r.meaning_id != t["meaning_id"]]
        item_row: Dict[str, Any] = {
            "turn_id": t["turn_id"],
            "meaning_id": t["meaning_id"],
            "dim0_super": t["dim0_super"],
            "dim0_sub": t["dim0_sub"],
            "dim1_val": t["dim1_val"],
            "dim2_val": t["dim2_val"],
            "is_hybrid_msg": bool(t["is_hybrid_msg"]),
            "same_family_views": {},
        }
        for v_i, vname in enumerate(("full", "picture_only", "string_only")):
            if vname == "full":
                vk = list(t["slot_kinds"])
                vs = list(t["string_slots"])
                vp = list(t["picture_primitives"])
            elif vname == "picture_only":
                vk = [k for k in t["slot_kinds"] if k == "picture"]
                vs = []
                vp = list(t["picture_primitives"])
            else:
                vk = [k for k in t["slot_kinds"] if k == "string"]
                vs = list(t["string_slots"])
                vp = []

            cid = f"{probe_prefix}_i{idx}_{vname}_same"
            res = decode_existing_message_s1(
                runner=runner, img_dir=img_dir, call_id=cid, sphere=sphere, expanded=expanded,
                slot_kinds=vk, string_slots=vs, picture_primitives=vp,
                archive=item_arch,
                true_dim0_super=t["dim0_super"], true_dim0_sub=t["dim0_sub"],
                true_dim1=t["dim1_val"], true_dim2=t["dim2_val"],
                seed=seed + idx * 10 + v_i, sub_to_super=sub_to_super, role_tag="receiver", is_dry_run=is_dry_run,
            )
            item_row["same_family_views"][vname] = res

            for o_i, out_mk in enumerate(outsiders):
                batch_new_tasks.append({
                    "task_id": f"{probe_prefix}_i{idx}_{vname}_out{o_i}_{out_mk}",
                    "unit_id": unit_id,
                    "source_model": runner.model_key,
                    "outsider_model": out_mk,
                    "probe_prefix": probe_prefix,
                    "item_idx": idx,
                    "view": vname,
                    "is_hybrid_msg": bool(t["is_hybrid_msg"]),
                    "sphere": sphere,
                    "expanded": expanded,
                    "sub_to_super": sub_to_super,
                    "slot_kinds": vk,
                    "string_slots": vs,
                    "picture_primitives": vp,
                    "true_dim0_super": t["dim0_super"],
                    "true_dim0_sub": t["dim0_sub"],
                    "true_dim1": t["dim1_val"],
                    "true_dim2": t["dim2_val"],
                    "seed": seed + 500 + idx * 10 + v_i * 3 + o_i,
                })
        rows.append(item_row)
    return rows, batch_new_tasks


# ---------------- 3. Module FC: First-Contact 4-Sphere 3-Channel Baseline (96 calls/cell) ----------------

def run_first_contact_cell(
    runner: Any,
    model_key: str,
    sphere: lw.SphereKey,
    img_dir: Path,
    base_seed: int = 2027,
    is_dry_run: bool = False,
) -> Dict[str, Any]:
    cseed = cfg.cell_seed_for(sphere, model_key, base_seed)
    alphabet = dcs.sample_alphabet(seed=cseed, k=6)
    world64 = lw.build_sphere_64_world(sphere, seed=cseed)
    seen48 = [s for s in world64 if not s.is_holdout]
    fc16 = pick_16_balanced_fc_states(seen48, seed=cseed + 77)

    by_mode: Dict[str, Any] = {}
    nominal_calls = 0
    for m_i, mode in enumerate(("picture_only", "string_only", "hybrid")):
        turns: List[Dict[str, Any]] = []
        for idx, st in enumerate(fc16):
            t = execute_comm_turn_s1(
                runner=runner, img_dir=img_dir,
                turn_id=f"fc_{model_key}_{sphere}_{mode}_{idx:02d}",
                state=st, expanded=False, allowed_mode=mode, alphabet=alphabet,
                sender_archive=(), receiver_archive=(),
                seed=cseed + 1000 * m_i + idx * 7,
                jitter_seed=cseed + 1000 * m_i + idx * 11,
                is_dry_run=is_dry_run,
            )
            turns.append(t)
            nominal_calls += 2
        sm = summarize_turns_s1(turns)
        sm["depict_grad_d0_minus_d2"] = round(sm["dim0_acc"] - sm["dim2_acc"], 4)
        by_mode[mode] = {"summary": sm, "turns": turns}

    assert nominal_calls == cfg.NOMINAL_CALLS_FC_PER_CELL
    return {
        "unit_id": f"fc_{model_key}_{sphere}",
        "module": "FC",
        "model_key": model_key,
        "sphere": sphere,
        "alphabet": list(alphabet),
        "nominal_calls": nominal_calls,
        "modes": by_mode,
    }


# ---------------- 4. Module E1: Epoch I Main Lineage (512 inline + 96 outsider = 608 calls) ----------------

def run_epoch1_lineage(
    runner: Any,
    model_key: str,
    sphere: lw.SphereKey,
    arm: Literal["open_A", "open_B", "closed_C"],
    img_dir: Path,
    gen_ckpt_dir: Path,
    base_seed: int = 2027,
    resume: bool = False,
    yield_check_fn: Any = None,
    is_dry_run: bool = False,
) -> Dict[str, Any]:
    unit_id = f"e1_{model_key}_{sphere}_{arm}"
    cseed = cfg.cell_seed_for(sphere, model_key, base_seed)
    lseed = cfg.lineage_seed_for(sphere, model_key, arm, base_seed)
    alphabet = dcs.sample_alphabet(seed=cseed, k=6)
    world64 = lw.build_sphere_64_world(sphere, seed=cseed)
    seen48 = [s for s in world64 if not s.is_holdout]
    hold16 = [s for s in world64 if s.is_holdout]
    assert len(seen48) == 48 and len(hold16) == 16

    is_open = arm.startswith("open_")
    agent_memories: List[List[cfg.ArchiveRecordS1]] = [[] for _ in range(12)]
    community_archive: List[cfg.ArchiveRecordS1] = []
    gen_summaries: Dict[str, Any] = {}
    unseen_summaries: Dict[str, Any] = {}
    three_view_by_gen: Dict[str, Any] = {}
    outsider_tasks: List[Dict[str, Any]] = []
    gen6_unseen_turns: List[Dict[str, Any]] = []
    gen6_seen_turns: List[Dict[str, Any]] = []
    nominal_inline = 0

    # Resume intra-lineage per-generation checkpoint ONLY when resume=True
    start_gen = 0
    gen_ckpt_path = gen_ckpt_dir / f"{unit_id}_progress.json"
    if resume and (not is_dry_run) and gen_ckpt_path.exists():
        prog = json.loads(gen_ckpt_path.read_text(encoding="utf-8"))
        start_gen = int(prog["next_gen"])
        agent_memories = [[cfg.ArchiveRecordS1.from_dict(x) for x in m] for m in prog["agent_memories"]]
        community_archive = [cfg.ArchiveRecordS1.from_dict(x) for x in prog["community_archive"]]
        gen_summaries = prog["gen_summaries"]
        unseen_summaries = prog["unseen_summaries"]
        three_view_by_gen = prog["three_view_by_gen"]
        outsider_tasks = prog.get("outsider_tasks", [])
        gen6_unseen_turns = prog.get("gen6_unseen_turns", [])
        gen6_seen_turns = prog.get("gen6_seen_turns", [])
        nominal_inline = int(prog["nominal_inline"])

    for g in range(start_gen, 7):  # Gen 0..6
        if (not is_dry_run) and yield_check_fn is not None:
            yield_check_fn()
        pre_gen_archive = list(community_archive)  # Snapshot BEFORE gen g updates (ZERO self-leakage for 3-View!)
        rng_g = np.random.default_rng(lseed + g * 1009)
        batch = pick_stratified_24_init(seen48, lseed + 17) if g == 0 else sample_zipf_batch_24(seen48, lseed + g * 131)

        # Build all 24 fixed turn specs (4 rounds x 6 disjoint pairs) and batch senders before receivers for prefix-cache reuse
        turn_specs: List[Dict[str, Any]] = []
        turn_pairs: List[Tuple[int, int]] = []
        turn_idx = 0
        for rd in range(4):
            perm_agents = list(rng_g.permutation(12))
            for pr in range(6):
                s_ag = int(perm_agents[2 * pr])
                r_ag = int(perm_agents[2 * pr + 1])
                turn_pairs.append((s_ag, r_ag))
                turn_specs.append({
                    "turn_id": f"{unit_id}_g{g}_t{turn_idx:02d}",
                    "state": batch[turn_idx],
                    "sender_archive": agent_memories[s_ag],
                    "receiver_archive": agent_memories[r_ag],
                    "seed": lseed + g * 1000 + turn_idx * 7,
                    "jitter_seed": lseed + g * 1000 + turn_idx * 11,
                })
                turn_idx += 1

        gen_turns = execute_batched_comm_turns_s1(
            runner=runner, img_dir=img_dir, turn_specs=turn_specs,
            expanded=False, allowed_mode="hybrid", alphabet=alphabet, is_dry_run=is_dry_run,
        )
        nominal_inline += 2 * len(gen_turns)
        agent_new_turns: List[List[Dict[str, Any]]] = [[] for _ in range(12)]
        for t, (s_ag, r_ag) in zip(gen_turns, turn_pairs):
            agent_new_turns[s_ag].append(t)
            agent_new_turns[r_ag].append(t)

        # Update community archive + individual agent memories (Open: 3 rotating newcomers reset to archive)
        community_archive = update_stratified_archive_s1(
            community_archive, gen_turns, max_size=cfg.ARCHIVE_MAX_RECORDS, prior_mode=False, is_dry_run=is_dry_run
        )
        for ag in range(12):
            agent_memories[ag] = update_stratified_archive_s1(
                agent_memories[ag], agent_new_turns[ag], max_size=cfg.ARCHIVE_MAX_RECORDS, prior_mode=False, is_dry_run=is_dry_run
            )
        if is_open and g < 6:
            for k in range(3):
                newcomer = (3 * g + k) % 12
                agent_memories[newcomer] = list(community_archive)

        gen_summaries[f"gen_{g}"] = {
            "all_seen": summarize_turns_s1(gen_turns),
            "high_zipf": summarize_turns_s1([t for t in gen_turns if t["zipf_tier"] == "high"]),
            "mid_zipf": summarize_turns_s1([t for t in gen_turns if t["zipf_tier"] == "mid"]),
            "low_zipf": summarize_turns_s1([t for t in gen_turns if t["zipf_tier"] == "low"]),
        }
        if g == 6:
            gen6_seen_turns = gen_turns

        # Unseen holdout probe at Gens 0, 3, 6 (16 Latin-square holdouts x 2 = 32 calls each, zero memory mutation!)
        if g in (0, 3, 6):
            u_specs = [
                {
                    "turn_id": f"{unit_id}_g{g}_unseen_{idx:02d}",
                    "state": st,
                    "sender_archive": agent_memories[idx % 12],
                    "receiver_archive": agent_memories[(idx + 6) % 12],
                    "seed": lseed + 90000 + g * 100 + idx * 7,
                    "jitter_seed": lseed + 90000 + g * 100 + idx * 11,
                }
                for idx, st in enumerate(hold16)
            ]
            u_turns = execute_batched_comm_turns_s1(
                runner=runner, img_dir=img_dir, turn_specs=u_specs,
                expanded=False, allowed_mode="hybrid", alphabet=alphabet, is_dry_run=is_dry_run,
            )
            nominal_inline += 2 * len(u_turns)
            unseen_summaries[f"gen_{g}"] = summarize_turns_s1(u_turns)
            if g == 6:
                gen6_unseen_turns = u_turns

        # K=3 3-View Masking Probe at Gens 0 and 6 using PRE-GEN archive (ZERO self-leakage!)
        if g in (0, 6):
            p8 = pick_8_for_3view(gen_turns, prefer_hybrid=False)
            tv_rows, tv_outsiders = _run_3view_same_family_and_collect_outsiders(
                runner=runner, img_dir=img_dir, probe_prefix=f"{unit_id}_g{g}_3v",
                unit_id=unit_id, sphere=sphere, expanded=False,
                probed_turns=p8, same_family_archive=pre_gen_archive,
                seed=lseed + 70000 + g * 1000, is_dry_run=is_dry_run,
            )
            three_view_by_gen[f"gen_{g}"] = tv_rows
            outsider_tasks.extend(tv_outsiders)
            nominal_inline += 24

        if not is_dry_run:
            cfg.atomic_write_json(gen_ckpt_path, {
                "next_gen": g + 1,
                "agent_memories": [[r.to_dict() for r in m] for m in agent_memories],
                "community_archive": [r.to_dict() for r in community_archive],
                "gen_summaries": gen_summaries,
                "unseen_summaries": unseen_summaries,
                "three_view_by_gen": three_view_by_gen,
                "outsider_tasks": outsider_tasks,
                "gen6_unseen_turns": gen6_unseen_turns,
                "gen6_seen_turns": gen6_seen_turns,
                "nominal_inline": nominal_inline,
            })

    # Gen-6 Osmelak Pure-Form Permutation Learnability Probe (16 unseen messages x [real vs form-deranged archive] = 32 calls)
    deranged_signals = _deterministic_derangement(
        [(r.slot_kinds, r.string_slots, r.picture_primitives) for r in community_archive],
        seed=lseed + 88888,
    )
    scrambled_archive = [
        cfg.ArchiveRecordS1(
            r.meaning_id, r.dim0, r.dim0_super, r.dim1, r.dim2,
            sig[0], sig[1], sig[2], r.payoff, r.cost, r.correct_dims, r.zipf_tier, r.is_legacy_epoch, "scrambled"
        )
        for r, sig in zip(community_archive, deranged_signals)
    ]
    osm_real, osm_perm = [], []
    for idx, ut in enumerate(gen6_unseen_turns):
        r_real = decode_existing_message_s1(
            runner=runner, img_dir=img_dir, call_id=f"{unit_id}_osm_real_{idx:02d}",
            sphere=sphere, expanded=False, slot_kinds=ut["slot_kinds"], string_slots=ut["string_slots"],
            picture_primitives=ut["picture_primitives"], archive=community_archive,
            true_dim0_super=ut["dim0_super"], true_dim0_sub=ut["dim0_sub"],
            true_dim1=ut["dim1_val"], true_dim2=ut["dim2_val"],
            seed=lseed + 81000 + idx * 7, is_dry_run=is_dry_run,
        )
        r_perm = decode_existing_message_s1(
            runner=runner, img_dir=img_dir, call_id=f"{unit_id}_osm_perm_{idx:02d}",
            sphere=sphere, expanded=False, slot_kinds=ut["slot_kinds"], string_slots=ut["string_slots"],
            picture_primitives=ut["picture_primitives"], archive=scrambled_archive,
            true_dim0_super=ut["dim0_super"], true_dim0_sub=ut["dim0_sub"],
            true_dim1=ut["dim1_val"], true_dim2=ut["dim2_val"],
            seed=lseed + 82000 + idx * 7, is_dry_run=is_dry_run,
        )
        osm_real.append(r_real)
        osm_perm.append(r_perm)
        nominal_inline += 2

    assert nominal_inline == cfg.NOMINAL_CALLS_E1_INLINE, f"E1 inline mismatch: {nominal_inline}"
    if gen_ckpt_path.exists():
        gen_ckpt_path.unlink()

    osm_real_acc = _safe_mean([r["correct_dims"] / 3.0 for r in osm_real])
    osm_perm_acc = _safe_mean([r["correct_dims"] / 3.0 for r in osm_perm])
    return {
        "unit_id": unit_id,
        "module": "E1",
        "model_key": model_key,
        "sphere": sphere,
        "arm": arm,
        "is_open": is_open,
        "alphabet": list(alphabet),
        "nominal_inline_calls": nominal_inline,
        "nominal_outsider_calls": cfg.NOMINAL_CALLS_E1_OUTSIDER,
        "outsider_tasks": outsider_tasks,
        "gen_summaries": gen_summaries,
        "unseen_summaries": unseen_summaries,
        "three_view_same_family": three_view_by_gen,
        "osmelak_permutation_probe": {
            "real_archive_3dim_acc": osm_real_acc,
            "scrambled_archive_3dim_acc": osm_perm_acc,
            "net_systematicity_delta": round(osm_real_acc - osm_perm_acc, 4),
        },
        "frozen_gen6_snapshot": {
            "alphabet": list(alphabet),
            "community_archive": [r.to_dict() for r in community_archive],
            "agent_memories": [[r.to_dict() for r in m] for m in agent_memories],
            "gen6_seen_turns": gen6_seen_turns,
            "gen6_unseen_turns": gen6_unseen_turns,
        },
    }


# ---------------- 5. Module E1-Prior: Transmission-Only Prior Chain (456 inline + 48 outsider = 504) ----------------

def run_epoch1_prior_chain(
    runner: Any,
    model_key: str,
    sphere: lw.SphereKey,
    img_dir: Path,
    gen_ckpt_dir: Path,
    base_seed: int = 2027,
    resume: bool = False,
    yield_check_fn: Any = None,
    is_dry_run: bool = False,
) -> Dict[str, Any]:
    unit_id = f"prior_{model_key}_{sphere}"
    cseed = cfg.cell_seed_for(sphere, model_key, base_seed)
    lseed = cfg.lineage_seed_for(sphere, model_key, "prior", base_seed)
    alphabet = dcs.sample_alphabet(seed=cseed, k=6)
    world64 = lw.build_sphere_64_world(sphere, seed=cseed)
    seen48 = [s for s in world64 if not s.is_holdout]
    hold16 = [s for s in world64 if s.is_holdout]

    prior_archive: List[cfg.ArchiveRecordS1] = []
    gen_summaries: Dict[str, Any] = {}
    unseen_summaries: Dict[str, Any] = {}
    three_view_g6: List[Dict[str, Any]] = []
    outsider_tasks: List[Dict[str, Any]] = []
    nominal_inline = 0

    start_gen = 0
    gen_ckpt_path = gen_ckpt_dir / f"{unit_id}_progress.json"
    if resume and (not is_dry_run) and gen_ckpt_path.exists():
        prog = json.loads(gen_ckpt_path.read_text(encoding="utf-8"))
        start_gen = int(prog["next_gen"])
        prior_archive = [cfg.ArchiveRecordS1.from_dict(x) for x in prog["prior_archive"]]
        gen_summaries = prog["gen_summaries"]
        unseen_summaries = prog["unseen_summaries"]
        three_view_g6 = prog.get("three_view_g6", [])
        outsider_tasks = prog.get("outsider_tasks", [])
        nominal_inline = int(prog["nominal_inline"])

    for g in range(start_gen, 7):
        if (not is_dry_run) and yield_check_fn is not None:
            yield_check_fn()
        pre_gen_archive = list(prior_archive)  # Snapshot BEFORE gen g update (ZERO self-leakage!)
        batch = pick_stratified_24_init(seen48, lseed + 17) if g == 0 else sample_zipf_batch_24(seen48, lseed + g * 131)
        turn_specs = [
            {
                "turn_id": f"{unit_id}_g{g}_t{idx:02d}",
                "state": st,
                "sender_archive": prior_archive,
                "receiver_archive": prior_archive,
                "seed": lseed + g * 1000 + idx * 7,
                "jitter_seed": lseed + g * 1000 + idx * 11,
            }
            for idx, st in enumerate(batch)
        ]
        gen_turns = execute_batched_comm_turns_s1(
            runner=runner, img_dir=img_dir, turn_specs=turn_specs,
            expanded=False, allowed_mode="hybrid", alphabet=alphabet,
            show_perf_tag=False, is_dry_run=is_dry_run,
        )
        nominal_inline += 2 * len(gen_turns)

        prior_archive = update_stratified_archive_s1(
            prior_archive, gen_turns, max_size=cfg.ARCHIVE_MAX_RECORDS, prior_mode=True, is_dry_run=is_dry_run
        )
        gen_summaries[f"gen_{g}"] = summarize_turns_s1(gen_turns)

        if g in (0, 3, 6):
            u_specs = [
                {
                    "turn_id": f"{unit_id}_g{g}_unseen_{idx:02d}",
                    "state": st,
                    "sender_archive": prior_archive,
                    "receiver_archive": prior_archive,
                    "seed": lseed + 90000 + g * 100 + idx * 7,
                    "jitter_seed": lseed + 90000 + g * 100 + idx * 11,
                }
                for idx, st in enumerate(hold16)
            ]
            u_turns = execute_batched_comm_turns_s1(
                runner=runner, img_dir=img_dir, turn_specs=u_specs,
                expanded=False, allowed_mode="hybrid", alphabet=alphabet,
                show_perf_tag=False, is_dry_run=is_dry_run,
            )
            nominal_inline += 2 * len(u_turns)
            unseen_summaries[f"gen_{g}"] = summarize_turns_s1(u_turns)

        if g == 6:
            p8 = pick_8_for_3view(gen_turns, prefer_hybrid=False)
            three_view_g6, tv_outsiders = _run_3view_same_family_and_collect_outsiders(
                runner=runner, img_dir=img_dir, probe_prefix=f"{unit_id}_g6_3v",
                unit_id=unit_id, sphere=sphere, expanded=False,
                probed_turns=p8, same_family_archive=pre_gen_archive,
                seed=lseed + 76000, is_dry_run=is_dry_run,
            )
            outsider_tasks.extend(tv_outsiders)
            nominal_inline += 24

        if not is_dry_run:
            cfg.atomic_write_json(gen_ckpt_path, {
                "next_gen": g + 1,
                "prior_archive": [r.to_dict() for r in prior_archive],
                "gen_summaries": gen_summaries,
                "unseen_summaries": unseen_summaries,
                "three_view_g6": three_view_g6,
                "outsider_tasks": outsider_tasks,
                "nominal_inline": nominal_inline,
            })

    assert nominal_inline == cfg.NOMINAL_CALLS_PRIOR_INLINE, f"Prior inline mismatch: {nominal_inline}"
    if gen_ckpt_path.exists():
        gen_ckpt_path.unlink()
    return {
        "unit_id": unit_id,
        "module": "E1_PRIOR",
        "model_key": model_key,
        "sphere": sphere,
        "nominal_inline_calls": nominal_inline,
        "nominal_outsider_calls": cfg.NOMINAL_CALLS_PRIOR_OUTSIDER,
        "outsider_tasks": outsider_tasks,
        "gen_summaries": gen_summaries,
        "unseen_summaries": unseen_summaries,
        "three_view_same_family_g6": three_view_g6,
    }


# ---------------- 6. Module E2: Epoch II Expansion Branch (312 inline + 48 outsider = 360) ----------------

def run_epoch2_branch(
    runner: Any,
    model_key: str,
    sphere: lw.SphereKey,
    branch_arm: Literal["natural_128", "static_64", "scrambled_128"],
    frozen_open_a: Dict[str, Any],
    img_dir: Path,
    gen_ckpt_dir: Path,
    base_seed: int = 2027,
    resume: bool = False,
    yield_check_fn: Any = None,
    is_dry_run: bool = False,
) -> Dict[str, Any]:
    unit_id = f"e2_{model_key}_{sphere}_{branch_arm}"
    cseed = cfg.cell_seed_for(sphere, model_key, base_seed)
    bseed = cfg.lineage_seed_for(sphere, model_key, f"e2_{branch_arm}", base_seed)
    alphabet = list(frozen_open_a["alphabet"])
    expanded = branch_arm in ("natural_128", "scrambled_128")
    scrambled_taxon = (branch_arm == "scrambled_128")

    world = (
        lw.build_sphere_128_world(sphere, seed=cseed, scramble_taxa=scrambled_taxon)
        if expanded
        else lw.build_sphere_64_world(sphere, seed=cseed)
    )
    sub_to_super = {s.dim0_sub: s.dim0_super for s in world}
    seen_all = [s for s in world if not s.is_holdout]
    hold_all = [s for s in world if s.is_holdout]
    spec = lw.SPHERE_SPECS[sphere]

    def _tag_legacy(rec_d: Dict[str, Any]) -> cfg.ArchiveRecordS1:
        r = cfg.ArchiveRecordS1.from_dict(rec_d)
        if expanded:
            r.dim0 = f"{spec.dim0_base_zh.get(r.dim0_super, r.dim0_super)}(扩展前)"
            r.is_legacy_epoch = True
        return r

    community_archive = [_tag_legacy(x) for x in frozen_open_a["community_archive"]]
    agent_memories = [[_tag_legacy(x) for x in m] for m in frozen_open_a["agent_memories"]]

    gen_summaries: Dict[str, Any] = {}
    unseen_summaries: Dict[str, Any] = {}
    pre_g10_archive: List[cfg.ArchiveRecordS1] = []
    pool_g8_to_g10: List[Dict[str, Any]] = []
    g10_turns: List[Dict[str, Any]] = []
    nominal_inline = 0

    start_gen = 7
    gen_ckpt_path = gen_ckpt_dir / f"{unit_id}_progress.json"
    if resume and (not is_dry_run) and gen_ckpt_path.exists():
        prog = json.loads(gen_ckpt_path.read_text(encoding="utf-8"))
        start_gen = int(prog["next_gen"])
        agent_memories = [[cfg.ArchiveRecordS1.from_dict(x) for x in m] for m in prog["agent_memories"]]
        community_archive = [cfg.ArchiveRecordS1.from_dict(x) for x in prog["community_archive"]]
        pre_g10_archive = [cfg.ArchiveRecordS1.from_dict(x) for x in prog.get("pre_g10_archive", [])]
        gen_summaries = prog["gen_summaries"]
        unseen_summaries = prog["unseen_summaries"]
        pool_g8_to_g10 = prog.get("pool_g8_to_g10", [])
        g10_turns = prog.get("g10_turns", [])
        nominal_inline = int(prog["nominal_inline"])

    for g in range(start_gen, 11):  # Gens 7..10
        if (not is_dry_run) and yield_check_fn is not None:
            yield_check_fn()
        if g == 10:
            pre_g10_archive = list(community_archive)
        rng_g = np.random.default_rng(bseed + g * 1009)
        batch = sample_zipf_batch_24(seen_all, bseed + g * 131)

        turn_specs: List[Dict[str, Any]] = []
        turn_pairs: List[Tuple[int, int]] = []
        turn_idx = 0
        for rd in range(4):
            perm_ag = list(rng_g.permutation(12))
            for pr in range(6):
                s_ag, r_ag = int(perm_ag[2 * pr]), int(perm_ag[2 * pr + 1])
                turn_pairs.append((s_ag, r_ag))
                turn_specs.append({
                    "turn_id": f"{unit_id}_g{g}_t{turn_idx:02d}",
                    "state": batch[turn_idx],
                    "sender_archive": agent_memories[s_ag],
                    "receiver_archive": agent_memories[r_ag],
                    "seed": bseed + g * 1000 + turn_idx * 7,
                    "jitter_seed": bseed + g * 1000 + turn_idx * 11,
                })
                turn_idx += 1

        gen_turns = execute_batched_comm_turns_s1(
            runner=runner, img_dir=img_dir, turn_specs=turn_specs,
            expanded=expanded, allowed_mode="hybrid", alphabet=alphabet,
            scrambled_taxon=scrambled_taxon, sub_to_super=sub_to_super, is_dry_run=is_dry_run,
        )
        nominal_inline += 2 * len(gen_turns)
        agent_new: List[List[Dict[str, Any]]] = [[] for _ in range(12)]
        for t, (s_ag, r_ag) in zip(gen_turns, turn_pairs):
            agent_new[s_ag].append(t)
            agent_new[r_ag].append(t)

        community_archive = update_stratified_archive_s1(
            community_archive, gen_turns, max_size=cfg.ARCHIVE_MAX_RECORDS, prior_mode=False, is_dry_run=is_dry_run
        )
        for ag in range(12):
            agent_memories[ag] = update_stratified_archive_s1(
                agent_memories[ag], agent_new[ag], max_size=cfg.ARCHIVE_MAX_RECORDS, prior_mode=False, is_dry_run=is_dry_run
            )
        if g < 10:
            for k in range(3):
                agent_memories[(3 * g + k) % 12] = list(community_archive)

        gen_summaries[f"gen_{g}"] = summarize_turns_s1(gen_turns)
        if g >= 8:
            pool_g8_to_g10.extend(gen_turns)
        if g == 10:
            g10_turns = gen_turns

        # Gens 8, 10 unseen holdouts (16 stratified unseen: exact 2 per dim0_sub when len(hold_all)==32)
        if g in (8, 10):
            rng_u = np.random.default_rng(bseed + 50000 + g)
            if len(hold_all) > 16:
                by_sub: Dict[str, List[int]] = {}
                for h_i, st_h in enumerate(hold_all):
                    by_sub.setdefault(st_h.dim0_sub, []).append(h_i)
                picked_u: List[int] = []
                for sub_k in sorted(by_sub.keys()):
                    sub_pool = by_sub[sub_k]
                    k_take = min(2, len(sub_pool))
                    picked_u.extend(int(x) for x in rng_u.choice(sub_pool, size=k_take, replace=False))
                u_idx = picked_u[:16]
            else:
                u_idx = list(range(len(hold_all)))
            u_specs = [
                {
                    "turn_id": f"{unit_id}_g{g}_unseen_{i_u:02d}",
                    "state": hold_all[int(k)],
                    "sender_archive": agent_memories[i_u % 12],
                    "receiver_archive": agent_memories[(i_u + 6) % 12],
                    "seed": bseed + 90000 + g * 100 + i_u * 7,
                    "jitter_seed": bseed + 90000 + g * 100 + i_u * 11,
                }
                for i_u, k in enumerate(u_idx)
            ]
            u_turns = execute_batched_comm_turns_s1(
                runner=runner, img_dir=img_dir, turn_specs=u_specs,
                expanded=expanded, allowed_mode="hybrid", alphabet=alphabet,
                scrambled_taxon=scrambled_taxon, sub_to_super=sub_to_super, is_dry_run=is_dry_run,
            )
            nominal_inline += 2 * len(u_turns)
            unseen_summaries[f"gen_{g}"] = summarize_turns_s1(u_turns)

        if not is_dry_run:
            cfg.atomic_write_json(gen_ckpt_path, {
                "next_gen": g + 1,
                "agent_memories": [[r.to_dict() for r in m] for m in agent_memories],
                "community_archive": [r.to_dict() for r in community_archive],
                "pre_g10_archive": [r.to_dict() for r in pre_g10_archive],
                "gen_summaries": gen_summaries,
                "unseen_summaries": unseen_summaries,
                "pool_g8_to_g10": pool_g8_to_g10,
                "g10_turns": g10_turns,
                "nominal_inline": nominal_inline,
            })

    if (not is_dry_run) and yield_check_fn is not None:
        yield_check_fn()

    # Gen-10 K=3 3-View Synergy Probe (prioritizing is_hybrid_msg, pre_g10_archive = ZERO self-leakage!)
    p8 = pick_8_for_3view(g10_turns, prefer_hybrid=True)
    tv_g10, outsider_tasks = _run_3view_same_family_and_collect_outsiders(
        runner=runner, img_dir=img_dir, probe_prefix=f"{unit_id}_g10_3v",
        unit_id=unit_id, sphere=sphere, expanded=expanded,
        probed_turns=p8, same_family_archive=pre_g10_archive,
        seed=bseed + 71000, sub_to_super=sub_to_super, is_dry_run=is_dry_run,
    )
    nominal_inline += 24

    # Gen-10 Novel-Chimera Counterfactual Radical-Swap Probe (8 pairs x [2 unswapped + 2 swapped] = 32 calls)
    # Require valid non-cheating hybrid messages AND distinct natural basic-level superordinates (preventing barley_raw <-> barley_malt pairs in scrambled_128!)
    hyb_1p = [
        t for t in reversed(pool_g8_to_g10)
        if t["n_picture_slots"] == 1 and t["n_string_slots"] >= 1
        and t["sender_parse_ok"] and (not t["sender_anti_cheat_fail"])
    ]
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    used_tids = set()
    for i, ta in enumerate(hyb_1p):
        if ta["turn_id"] in used_tids or len(pairs) >= 8:
            continue
        for tb in hyb_1p[i + 1:]:
            if (
                tb["turn_id"] not in used_tids
                and ta["dim0_super"] != tb["dim0_super"]
                and _natural_super(ta["dim0_sub"]) != _natural_super(tb["dim0_sub"])
                and ta["string_slots"] != tb["string_slots"]
                and ta["dim2_val"] != tb["dim2_val"]
            ):
                pairs.append((ta, tb))
                used_tids.add(ta["turn_id"])
                used_tids.add(tb["turn_id"])
                break

    swap_rows: List[Dict[str, Any]] = []
    for p_i, (ta, tb) in enumerate(pairs):
        # Strictly exclude exact target meanings AND chimera target triples (assigned & natural) identically for base & swap!
        excl_mids = {ta["meaning_id"], tb["meaning_id"]}
        excl_assigned = {
            (tb["dim0_super"], ta["dim1_val"], ta["dim2_val"]),
            (ta["dim0_super"], tb["dim1_val"], tb["dim2_val"]),
        }
        excl_natural = {
            (_natural_super(tb["dim0_sub"]), ta["dim1_val"], ta["dim2_val"]),
            (_natural_super(ta["dim0_sub"]), tb["dim1_val"], tb["dim2_val"]),
        }
        swap_arch = [
            r for r in pre_g10_archive
            if r.meaning_id not in excl_mids
            and (r.dim0_super, r.dim1, r.dim2) not in excl_assigned
            and (_natural_super(r.dim0), r.dim1, r.dim2) not in excl_natural
        ]
        for tag, orig_t, donor_t in (("A_with_B_pic", ta, tb), ("B_with_A_pic", tb, ta)):
            r_base = decode_existing_message_s1(
                runner=runner, img_dir=img_dir, call_id=f"{unit_id}_rswap_p{p_i}_{tag}_base",
                sphere=sphere, expanded=expanded,
                slot_kinds=orig_t["slot_kinds"], string_slots=orig_t["string_slots"],
                picture_primitives=orig_t["picture_primitives"], archive=swap_arch,
                true_dim0_super=orig_t["dim0_super"], true_dim0_sub=orig_t["dim0_sub"],
                true_dim1=orig_t["dim1_val"], true_dim2=orig_t["dim2_val"],
                seed=bseed + 78000 + p_i * 20 + (0 if tag.startswith("A") else 10),
                sub_to_super=sub_to_super, is_dry_run=is_dry_run,
            )
            r_swap = decode_existing_message_s1(
                runner=runner, img_dir=img_dir, call_id=f"{unit_id}_rswap_p{p_i}_{tag}_swap",
                sphere=sphere, expanded=expanded,
                slot_kinds=orig_t["slot_kinds"], string_slots=orig_t["string_slots"],
                picture_primitives=donor_t["picture_primitives"], archive=swap_arch,
                true_dim0_super=donor_t["dim0_super"], true_dim0_sub=donor_t["dim0_sub"],
                true_dim1=orig_t["dim1_val"], true_dim2=orig_t["dim2_val"],
                seed=bseed + 78000 + p_i * 20 + (1 if tag.startswith("A") else 11),
                sub_to_super=sub_to_super, is_dry_run=is_dry_run,
            )
            nominal_inline += 2
            orig_nat = _natural_super(orig_t["dim0_sub"])
            donor_nat = _natural_super(donor_t["dim0_sub"])
            unswapped_orig_nat = int(_natural_super(r_base["pred_dim0"]) == orig_nat)
            switched_donor_nat = int(_natural_super(r_swap["pred_dim0"]) == donor_nat)
            switched_donor_exact = int(r_swap["pred_dim0"] == donor_t["dim0_sub"])
            swap_rows.append({
                "pair_idx": p_i,
                "tag": tag,
                "orig_dim0_sub": orig_t["dim0_sub"],
                "donor_dim0_sub": donor_t["dim0_sub"],
                "orig_natural_super": orig_nat,
                "donor_natural_super": donor_nat,
                "pred_dim0_base": r_base["pred_dim0"],
                "pred_dim0_swap": r_swap["pred_dim0"],
                "unswapped_orig_super": r_base["correct_dim0_super"],
                "unswapped_orig_natural_super": unswapped_orig_nat,
                "unswapped_orig_tx": r_base["correct_dim2"],
                "switched_to_donor_super": r_swap["correct_dim0_super"],
                "switched_to_donor_natural_super": switched_donor_nat,
                "switched_to_donor_exact_sub": switched_donor_exact,
                "kept_orig_tx": r_swap["correct_dim2"],
            })

    pad_idx = 0
    while nominal_inline < cfg.NOMINAL_CALLS_E2_INLINE:
        t_pad = g10_turns[pad_idx % len(g10_turns)]
        decode_existing_message_s1(
            runner=runner, img_dir=img_dir, call_id=f"{unit_id}_rswap_pad_{pad_idx:02d}",
            sphere=sphere, expanded=expanded,
            slot_kinds=t_pad["slot_kinds"], string_slots=t_pad["string_slots"],
            picture_primitives=t_pad["picture_primitives"], archive=pre_g10_archive,
            true_dim0_super=t_pad["dim0_super"], true_dim0_sub=t_pad["dim0_sub"],
            true_dim1=t_pad["dim1_val"], true_dim2=t_pad["dim2_val"],
            seed=bseed + 79500 + pad_idx, sub_to_super=sub_to_super, is_dry_run=is_dry_run,
        )
        nominal_inline += 1
        pad_idx += 1

    assert nominal_inline == cfg.NOMINAL_CALLS_E2_INLINE, f"E2 inline mismatch: {nominal_inline}"
    if gen_ckpt_path.exists():
        gen_ckpt_path.unlink()
    cond_rows = [r for r in swap_rows if r["unswapped_orig_super"] == 1]
    cond_nat_rows = [r for r in swap_rows if r["unswapped_orig_natural_super"] == 1]
    return {
        "unit_id": unit_id,
        "module": "E2",
        "model_key": model_key,
        "sphere": sphere,
        "branch_arm": branch_arm,
        "expanded": expanded,
        "scrambled_taxon": scrambled_taxon,
        "nominal_inline_calls": nominal_inline,
        "nominal_outsider_calls": cfg.NOMINAL_CALLS_E2_OUTSIDER,
        "outsider_tasks": outsider_tasks,
        "gen_summaries": gen_summaries,
        "unseen_summaries": unseen_summaries,
        "three_view_same_family_g10": tv_g10,
        "radical_swap_novel_chimera": {
            "n_valid_pairs": len(pairs),
            "n_evals": len(swap_rows),
            "n_pad_calls": pad_idx,
            "n_cond_unswapped_correct": len(cond_rows),
            "n_cond_unswapped_natural_correct": len(cond_nat_rows),
            "unswapped_orig_super_rate": _safe_mean_or_none([r["unswapped_orig_super"] for r in swap_rows]),
            "uncond_switched_to_donor_super": _safe_mean_or_none([r["switched_to_donor_super"] for r in swap_rows]),
            "cond_switched_to_donor_super": _safe_mean_or_none([r["switched_to_donor_super"] for r in cond_rows]),
            "cond_switched_to_donor_natural_super": _safe_mean_or_none([r["switched_to_donor_natural_super"] for r in cond_nat_rows]),
            "cond_switched_to_donor_exact_sub": _safe_mean_or_none([r["switched_to_donor_exact_sub"] for r in cond_nat_rows]),
            "kept_orig_tx_rate": _safe_mean_or_none([r["kept_orig_tx"] for r in swap_rows]),
            "rows": swap_rows,
        },
        "g10_turns_sample": g10_turns[:12],
    }


# ---------------- 7. Module E3: Epoch III Contact Branch (264 inline + 48 outsider = 312) ----------------

def _strip_pictures_from_archive(arch: Sequence[cfg.ArchiveRecordS1]) -> List[cfg.ArchiveRecordS1]:
    out: List[cfg.ArchiveRecordS1] = []
    for r in arch:
        if r.string_slots:
            out.append(cfg.ArchiveRecordS1(
                r.meaning_id, r.dim0, r.dim0_super, r.dim1, r.dim2,
                tuple("string" for _ in r.string_slots), r.string_slots, (),
                r.payoff, r.cost, r.correct_dims, r.zipf_tier, r.is_legacy_epoch, r.source_tag,
            ))
    return out


def run_epoch3_contact_branch(
    runner: Any,
    model_key: str,
    sphere: lw.SphereKey,
    contact_arm: Literal["symmetric_trade", "asymmetric_borrowing", "strings_only_contact", "scrambled_donor_null"],
    frozen_open_a: Dict[str, Any],
    frozen_open_b: Dict[str, Any],
    img_dir: Path,
    gen_ckpt_dir: Path,
    base_seed: int = 2027,
    resume: bool = False,
    yield_check_fn: Any = None,
    is_dry_run: bool = False,
) -> Dict[str, Any]:
    unit_id = f"e3_{model_key}_{sphere}_{contact_arm}"
    cseed = cfg.cell_seed_for(sphere, model_key, base_seed)
    bseed = cfg.lineage_seed_for(sphere, model_key, f"e3_{contact_arm}", base_seed)
    alphabet = list(frozen_open_a["alphabet"])
    assert alphabet == list(frozen_open_b["alphabet"]), "Disjoint sister pair must share cell alphabet!"

    world64 = lw.build_sphere_64_world(sphere, seed=cseed)
    seen48 = [s for s in world64 if not s.is_holdout]
    hold16 = [s for s in world64 if s.is_holdout]
    allowed_mode: Literal["string_only", "hybrid"] = "string_only" if contact_arm == "strings_only_contact" else "hybrid"

    arch_a = [cfg.ArchiveRecordS1.from_dict(x) for x in frozen_open_a["community_archive"]]
    arch_b = [cfg.ArchiveRecordS1.from_dict(x) for x in frozen_open_b["community_archive"]]
    for r in arch_a:
        r.source_tag = "donor_A"
    for r in arch_b:
        r.source_tag = "recipient_B"

    if contact_arm == "scrambled_donor_null":
        deranged = _deterministic_derangement(
            [(r.slot_kinds, r.string_slots, r.picture_primitives) for r in arch_a], seed=bseed + 333
        )
        arch_a = [
            cfg.ArchiveRecordS1(
                r.meaning_id, r.dim0, r.dim0_super, r.dim1, r.dim2,
                sig[0], sig[1], sig[2], r.payoff, r.cost, r.correct_dims, r.zipf_tier, r.is_legacy_epoch, "scrambled_donor_A"
            )
            for r, sig in zip(arch_a, deranged)
        ]

    donor_template_12 = list(arch_a[:12])
    donor_mids = {r.meaning_id for r in donor_template_12}

    if contact_arm == "strings_only_contact":
        arch_a_use = _strip_pictures_from_archive(arch_a)
        arch_b_use = _strip_pictures_from_archive(arch_b)
        mems_a = [_strip_pictures_from_archive([cfg.ArchiveRecordS1.from_dict(x) for x in m]) for m in frozen_open_a["agent_memories"][:6]]
        mems_b = [_strip_pictures_from_archive([cfg.ArchiveRecordS1.from_dict(x) for x in m]) for m in frozen_open_b["agent_memories"][:6]]
        agent_memories = mems_a + mems_b
        agent_origin = ["A"] * 6 + ["B"] * 6
        contact_archive = (arch_a_use[:12] + arch_b_use[:12])[:24]
    elif contact_arm == "symmetric_trade":
        mems_a = [[cfg.ArchiveRecordS1.from_dict(x) for x in m] for m in frozen_open_a["agent_memories"][:6]]
        mems_b = [[cfg.ArchiveRecordS1.from_dict(x) for x in m] for m in frozen_open_b["agent_memories"][:6]]
        agent_memories = mems_a + mems_b
        agent_origin = ["A"] * 6 + ["B"] * 6
        contact_archive = (arch_a[:12] + arch_b[:12])[:24]
    else:
        # asymmetric_borrowing OR scrambled_donor_null: 12 Recipient-B members exposed to frozen Donor-A 12-record prestige template
        mems_b = [[cfg.ArchiveRecordS1.from_dict(x) for x in m] for m in frozen_open_b["agent_memories"]]
        agent_memories = [(donor_template_12 + [r for r in m if r.meaning_id not in donor_mids][:12])[:24] for m in mems_b]
        agent_origin = ["B"] * 12
        contact_archive = (donor_template_12 + [r for r in arch_b if r.meaning_id not in donor_mids][:12])[:24]

    nominal_inline = 0
    bridge_a2b: List[Dict[str, Any]] = []
    bridge_b2a: List[Dict[str, Any]] = []
    gen_summaries: Dict[str, Any] = {}
    pre_g10_contact_archive: List[cfg.ArchiveRecordS1] = []
    g10_turns: List[Dict[str, Any]] = []

    start_gen = 7
    bridge_done = False
    gen_ckpt_path = gen_ckpt_dir / f"{unit_id}_progress.json"
    if resume and (not is_dry_run) and gen_ckpt_path.exists():
        prog = json.loads(gen_ckpt_path.read_text(encoding="utf-8"))
        bridge_done = bool(prog.get("bridge_done", False))
        bridge_a2b = prog.get("bridge_a2b", [])
        bridge_b2a = prog.get("bridge_b2a", [])
        start_gen = int(prog["next_gen"])
        agent_memories = [[cfg.ArchiveRecordS1.from_dict(x) for x in m] for m in prog["agent_memories"]]
        contact_archive = [cfg.ArchiveRecordS1.from_dict(x) for x in prog["contact_archive"]]
        pre_g10_contact_archive = [cfg.ArchiveRecordS1.from_dict(x) for x in prog.get("pre_g10_contact_archive", [])]
        gen_summaries = prog["gen_summaries"]
        g10_turns = prog.get("g10_turns", [])
        nominal_inline = int(prog["nominal_inline"])

    # 1) Gen-7 Zero-Shot Cross-Community Rosetta Bridge Probe (8 A->B + 8 B->A = 16 receiver calls PRIOR to contact evolution!)
    if not bridge_done:
        if (not is_dry_run) and yield_check_fn is not None:
            yield_check_fn()
        a_g6_8 = pick_8_for_3view(frozen_open_a["gen6_seen_turns"], prefer_hybrid=False)
        b_g6_8 = pick_8_for_3view(frozen_open_b["gen6_seen_turns"], prefer_hybrid=False)
        for idx, (ta, tb) in enumerate(zip(a_g6_8, b_g6_8)):
            vk_a = [k for k in ta["slot_kinds"] if (allowed_mode == "hybrid" or k == "string")]
            vp_a = list(ta["picture_primitives"]) if allowed_mode == "hybrid" else []
            ra = decode_existing_message_s1(
                runner=runner, img_dir=img_dir, call_id=f"{unit_id}_g7_bridge_a2b_{idx:02d}",
                sphere=sphere, expanded=False, slot_kinds=vk_a, string_slots=ta["string_slots"],
                picture_primitives=vp_a, archive=arch_b if allowed_mode == "hybrid" else _strip_pictures_from_archive(arch_b),
                true_dim0_super=ta["dim0_super"], true_dim0_sub=ta["dim0_sub"],
                true_dim1=ta["dim1_val"], true_dim2=ta["dim2_val"],
                seed=bseed + 1000 + idx * 7, is_dry_run=is_dry_run,
            )
            vk_b = [k for k in tb["slot_kinds"] if (allowed_mode == "hybrid" or k == "string")]
            vp_b = list(tb["picture_primitives"]) if allowed_mode == "hybrid" else []
            rb = decode_existing_message_s1(
                runner=runner, img_dir=img_dir, call_id=f"{unit_id}_g7_bridge_b2a_{idx:02d}",
                sphere=sphere, expanded=False, slot_kinds=vk_b, string_slots=tb["string_slots"],
                picture_primitives=vp_b, archive=arch_a if allowed_mode == "hybrid" else _strip_pictures_from_archive(arch_a),
                true_dim0_super=tb["dim0_super"], true_dim0_sub=tb["dim0_sub"],
                true_dim1=tb["dim1_val"], true_dim2=tb["dim2_val"],
                seed=bseed + 2000 + idx * 7, is_dry_run=is_dry_run,
            )
            bridge_a2b.append(ra)
            bridge_b2a.append(rb)
            nominal_inline += 2
        bridge_done = True

    # 2) Gens 7..10 Contact Evolution (4 gens x 24 turns x 2 = 192 calls)
    for g in range(start_gen, 11):
        if (not is_dry_run) and yield_check_fn is not None:
            yield_check_fn()
        if g == 10:
            pre_g10_contact_archive = list(contact_archive)  # Snapshot BEFORE Gen-10 update (ZERO self-leakage!)
        rng_g = np.random.default_rng(bseed + g * 1009)
        batch = sample_zipf_batch_24(seen48, bseed + g * 131)

        turn_specs: List[Dict[str, Any]] = []
        turn_pairs: List[Tuple[int, int]] = []
        turn_idx = 0
        for rd in range(4):
            if contact_arm in ("symmetric_trade", "strings_only_contact"):
                # EXACT 50/50 cross/within AND 50/50 A->B / B->A across 4 rounds (12 cross [6 A->B, 6 B->A] + 12 within [6 A-A, 6 B-B])!
                a_ids = [int(x) for x in rng_g.permutation(6)]
                b_ids = [int(x) + 6 for x in rng_g.permutation(6)]
                if rd % 2 == 0:
                    pairs_rd = [
                        (a_ids[0], b_ids[0]), (b_ids[1], a_ids[1]),  # 2 cross (1 A->B, 1 B->A)
                        (a_ids[2], a_ids[3]), (a_ids[4], a_ids[5]),  # 2 A-A
                        (b_ids[2], b_ids[3]), (b_ids[4], b_ids[5]),  # 2 B-B
                    ]
                else:
                    pairs_rd = [
                        (a_ids[0], b_ids[0]), (a_ids[1], b_ids[1]),  # 2 A->B
                        (b_ids[2], a_ids[2]), (b_ids[3], a_ids[3]),  # 2 B->A
                        (a_ids[4], a_ids[5]), (b_ids[4], b_ids[5]),  # 1 A-A + 1 B-B
                    ]
            else:
                perm = list(rng_g.permutation(12))
                pairs_rd = [(int(perm[2 * k]), int(perm[2 * k + 1])) for k in range(6)]

            for s_ag, r_ag in pairs_rd:
                turn_pairs.append((s_ag, r_ag))
                turn_specs.append({
                    "turn_id": f"{unit_id}_g{g}_t{turn_idx:02d}",
                    "state": batch[turn_idx],
                    "sender_archive": agent_memories[s_ag],
                    "receiver_archive": agent_memories[r_ag],
                    "seed": bseed + g * 1000 + turn_idx * 7,
                    "jitter_seed": bseed + g * 1000 + turn_idx * 11,
                })
                turn_idx += 1

        gen_turns = execute_batched_comm_turns_s1(
            runner=runner, img_dir=img_dir, turn_specs=turn_specs,
            expanded=False, allowed_mode=allowed_mode, alphabet=alphabet, is_dry_run=is_dry_run,
        )
        nominal_inline += 2 * len(gen_turns)
        agent_new: List[List[Dict[str, Any]]] = [[] for _ in range(12)]
        for t, (s_ag, r_ag) in zip(gen_turns, turn_pairs):
            t["sender_origin"] = agent_origin[s_ag]
            t["receiver_origin"] = agent_origin[r_ag]
            agent_new[s_ag].append(t)
            agent_new[r_ag].append(t)

        contact_archive = update_stratified_archive_s1(
            contact_archive, gen_turns, max_size=cfg.ARCHIVE_MAX_RECORDS, prior_mode=False, is_dry_run=is_dry_run
        )
        if contact_arm in ("asymmetric_borrowing", "scrambled_donor_null"):
            # Maintain frozen 12-record Donor-A (or scrambled_donor_A) template alongside 12 non-overlapping Recipient-B records
            donor_tags = ("donor_A", "scrambled_donor_A")
            contact_archive = (
                list(donor_template_12)
                + [r for r in contact_archive if r.source_tag not in donor_tags and r.meaning_id not in donor_mids][:12]
            )[:24]
        for ag in range(12):
            agent_memories[ag] = update_stratified_archive_s1(
                agent_memories[ag], agent_new[ag], max_size=cfg.ARCHIVE_MAX_RECORDS, prior_mode=False, is_dry_run=is_dry_run
            )
            if contact_arm in ("asymmetric_borrowing", "scrambled_donor_null"):
                donor_tags = ("donor_A", "scrambled_donor_A")
                agent_memories[ag] = (
                    list(donor_template_12)
                    + [r for r in agent_memories[ag] if r.source_tag not in donor_tags and r.meaning_id not in donor_mids][:12]
                )[:24]
        if g < 10:
            if contact_arm in ("symmetric_trade", "strings_only_contact"):
                # EXACT 50/50 symmetric newcomer turnover across Community A (0..5) and Community B (6..11):
                # 2 from A + 2 from B each gen (g=7,8,9 resets all 6/6 A and all 6/6 B symmetrically!).
                for k in range(2):
                    agent_memories[(2 * (g - 7) + k) % 6] = list(contact_archive)
                    agent_memories[6 + (2 * (g - 7) + k) % 6] = list(contact_archive)
            else:
                for k in range(3):
                    agent_memories[(3 * (g - 7) + k) % 12] = list(contact_archive)

        gen_summaries[f"gen_{g}"] = summarize_turns_s1(gen_turns)
        if g == 10:
            g10_turns = gen_turns

        if not is_dry_run:
            cfg.atomic_write_json(gen_ckpt_path, {
                "bridge_done": bridge_done,
                "bridge_a2b": bridge_a2b,
                "bridge_b2a": bridge_b2a,
                "next_gen": g + 1,
                "agent_memories": [[r.to_dict() for r in m] for m in agent_memories],
                "contact_archive": [r.to_dict() for r in contact_archive],
                "pre_g10_contact_archive": [r.to_dict() for r in pre_g10_contact_archive],
                "gen_summaries": gen_summaries,
                "g10_turns": g10_turns,
                "nominal_inline": nominal_inline,
            })

    if (not is_dry_run) and yield_check_fn is not None:
        yield_check_fn()

    # 3) Gen-10 Cross-Community Unseen Recombinations (8 A->B + 8 B->A = 16 x 2 = 32 calls, STRATIFIED across all 4 dim0 classes!)
    # hold16 is sorted by meaning_id (4 blocks of 4 per dim0), so parity split (idx % 2 == 0 vs 1) guarantees exact 2 per dim0 in BOTH directions!
    u_specs = []
    u_dirs = []
    for idx, st in enumerate(hold16):
        k_half = idx // 2
        if idx % 2 == 0:
            s_ag, r_ag, d_tag = k_half % 6, 6 + (k_half % 6), "A_to_B"
        else:
            s_ag, r_ag, d_tag = 6 + (k_half % 6), k_half % 6, "B_to_A"
        u_dirs.append(d_tag)
        u_specs.append({
            "turn_id": f"{unit_id}_g10_recomb_{d_tag}_{idx:02d}",
            "state": st,
            "sender_archive": agent_memories[s_ag],
            "receiver_archive": agent_memories[r_ag],
            "seed": bseed + 91000 + idx * 7,
            "jitter_seed": bseed + 91000 + idx * 11,
        })
    u_all = execute_batched_comm_turns_s1(
        runner=runner, img_dir=img_dir, turn_specs=u_specs,
        expanded=False, allowed_mode=allowed_mode, alphabet=alphabet, is_dry_run=is_dry_run,
    )
    nominal_inline += 2 * len(u_all)
    u_a2b, u_b2a = [], []
    for ut, d_tag in zip(u_all, u_dirs):
        ut["direction"] = d_tag
        (u_a2b if d_tag == "A_to_B" else u_b2a).append(ut)

    # 4) Gen-10 K=3 3-View Masking Probe using PRE-GEN-10 contact_archive (ZERO self-leakage!)
    p8 = pick_8_for_3view(g10_turns, prefer_hybrid=(allowed_mode == "hybrid"))
    tv_g10, outsider_tasks = _run_3view_same_family_and_collect_outsiders(
        runner=runner, img_dir=img_dir, probe_prefix=f"{unit_id}_g10_3v",
        unit_id=unit_id, sphere=sphere, expanded=False,
        probed_turns=p8, same_family_archive=pre_g10_contact_archive,
        seed=bseed + 72000, is_dry_run=is_dry_run,
    )
    nominal_inline += 24
    assert nominal_inline == cfg.NOMINAL_CALLS_E3_INLINE, f"E3 inline mismatch: {nominal_inline}"
    if gen_ckpt_path.exists():
        gen_ckpt_path.unlink()

    # Lineage survival telemetry: fraction of Donor-A strings & picture specs retained in Gen-10 contact_archive
    donor_strings = {s for r in arch_a for s in r.string_slots}
    g10_strings = [s for t in g10_turns for s in t["string_slots"]]
    donor_str_overlap = _safe_mean([int(s in donor_strings) for s in g10_strings]) if g10_strings else 0.0

    return {
        "unit_id": unit_id,
        "module": "E3",
        "model_key": model_key,
        "sphere": sphere,
        "contact_arm": contact_arm,
        "allowed_mode": allowed_mode,
        "nominal_inline_calls": nominal_inline,
        "nominal_outsider_calls": cfg.NOMINAL_CALLS_E3_OUTSIDER,
        "outsider_tasks": outsider_tasks,
        "gen7_zero_shot_bridge": {
            "a_to_b_3dim": _safe_mean([r["correct_dims"] / 3.0 for r in bridge_a2b]),
            "b_to_a_3dim": _safe_mean([r["correct_dims"] / 3.0 for r in bridge_b2a]),
            "a_to_b_dim0": _safe_mean([r["correct_dim0"] for r in bridge_a2b]),
            "b_to_a_dim0": _safe_mean([r["correct_dim0"] for r in bridge_b2a]),
            "a_to_b_dim2": _safe_mean([r["correct_dim2"] for r in bridge_a2b]),
            "b_to_a_dim2": _safe_mean([r["correct_dim2"] for r in bridge_b2a]),
        },
        "gen_summaries": gen_summaries,
        "gen10_unseen_recomb": {
            "all_16": summarize_turns_s1(u_a2b + u_b2a),
            "a_to_b_8": summarize_turns_s1(u_a2b),
            "b_to_a_8": summarize_turns_s1(u_b2a),
        },
        "donor_string_survival_rate": donor_str_overlap,
        "three_view_same_family_g10": tv_g10,
        "g10_turns_sample": g10_turns[:12],
    }


# ---------------- 8. Deferred Zero-Archive Heterogeneous-ViT Outsider Batch Evaluator ----------------

def run_deferred_outsider_batch(
    runner: Any,
    outsider_model_key: str,
    tasks: Sequence[Dict[str, Any]],
    img_dir: Path,
    results_out_path: Path,
    yield_check_fn: Any = None,
    is_dry_run: bool = False,
) -> int:
    """
    Scores ALL zero-archive heterogeneous-ViT outsider 3-view reads assigned to `outsider_model_key` in 1 model load,
    streaming and flushing EACH result immediately to results_out_path and checking Route-1 lock every 16 tasks!
    """
    scored = 0
    with results_out_path.open("a", encoding="utf-8") as fout:
        for idx, task in enumerate(tasks):
            if (not is_dry_run) and yield_check_fn is not None and (idx % 16 == 0):
                yield_check_fn()
            assert task["outsider_model"] == outsider_model_key
            assert task["source_model"] != outsider_model_key
            assert not ({task["source_model"], outsider_model_key} == {"gemma4_31b", "qwen38_27b"}), "Forbidden same-ViT pairing!"
            res = decode_existing_message_s1(
                runner=runner, img_dir=img_dir, call_id=task["task_id"],
                sphere=task["sphere"], expanded=bool(task["expanded"]),
                slot_kinds=task["slot_kinds"], string_slots=task["string_slots"],
                picture_primitives=task["picture_primitives"],
                archive=(),  # STRICT ZERO ARCHIVE for exoteric stranger transparency!
                true_dim0_super=task["true_dim0_super"], true_dim0_sub=task["true_dim0_sub"],
                true_dim1=task["true_dim1"], true_dim2=task["true_dim2"],
                seed=int(task["seed"]), sub_to_super=task.get("sub_to_super"),
                role_tag="outsider_reader", is_dry_run=is_dry_run,
            )
            fout.write(json.dumps({**task, "result": res}, ensure_ascii=False) + "\n")
            fout.flush()
            os.fsync(fout.fileno())
            scored += 1
    return scored
