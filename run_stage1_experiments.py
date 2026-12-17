#!/usr/bin/env python3
"""
Route 2 v18 Stage-1 Formal Experiment Orchestrator (Wave 0 -> Wave 1A -> Wave 1B -> Wave 2 -> Wave 3).

Supports:
- `--dry-run-cpu --wave all`: verifies all 69,504 nominal Stage-1 calls end-to-end on CPU in < 30s
- `--live-gpu --wave {0,1a,1b,2,3,all} --resume`: sequential single-model loading under strict
  48 GB Route-1/Route-2 memory lock, automatic Wave-0 0.0000 pp prefix-cache parity gate + 24-archive
  stress test, atomic checkpoints after every unit & every generation, and deferred two-pass outsider batching.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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
import mlx_vlm_runner as runner17  # noqa: E402
import prompts_and_runner as pr18  # noqa: E402
import stage1_config as cfg  # noqa: E402
import stage1_evolution_engine as eng  # noqa: E402
import stage1_stats_and_synthesis as stats_mod  # noqa: E402


def _check_yield_to_route1() -> None:
    if cfg.route1_lock_active():
        raise RuntimeError(
            f"Route-1 memory lock detected ({cfg.ROUTE1_LOCK_PATH}); yielding GPU cleanly (safe to --resume later)."
        )


def _make_runner(model_key: str, raw_log_path: Path, is_dry_run: bool, use_prefix_cache: bool) -> Any:
    if is_dry_run:
        return cfg.Stage1DryRunMock(model_key=model_key, raw_log_path=raw_log_path, use_prefix_cache=use_prefix_cache)
    _check_yield_to_route1()
    return cfg.Stage1MLXVLMRunner(model_key=model_key, raw_log_path=raw_log_path, use_prefix_cache=use_prefix_cache)


def _load_prefix_cache_flags(out_dir: Path) -> Dict[str, bool]:
    w0_p = out_dir / "wave0_preflight_summary.json"
    if not w0_p.exists():
        return {mk: False for mk in cfg.MODEL_ORDER}
    w0 = json.loads(w0_p.read_text(encoding="utf-8"))
    return {mk: bool(w0.get("models", {}).get(mk, {}).get("prefix_cache_approved", False)) for mk in cfg.MODEL_ORDER}


# ---------------- Wave 0: 4-Model Exact Stage-1 Prefix-Cache Parity (0.0000 pp) + 24-Archive Stress Test ----------------

def _build_synthetic_24_archive(sphere: lw.SphereKey, alphabet: Sequence[str]) -> List[cfg.ArchiveRecordS1]:
    w64 = lw.build_sphere_64_world(sphere, seed=2027)
    seen = [s for s in w64 if not s.is_holdout][:24]
    toks = ["".join([alphabet[(i + j) % len(alphabet)] for j in range(2)]) for i in range(24)]
    glyph_bank = [
        ({"kind": "line", "params": [8, 14, 8, 2]}, {"kind": "line", "params": [8, 9, 4, 5]}, {"kind": "line", "params": [8, 9, 12, 5]}),
        ({"kind": "circle", "params": [8, 8, 5]}, {"kind": "dot", "params": [8, 8]}),
        ({"kind": "arc", "params": [8, 7, 5, 15, 165]}, {"kind": "line", "params": [3, 8, 13, 8]}),
        ({"kind": "line", "params": [2, 13, 8, 3]}, {"kind": "line", "params": [14, 13, 8, 3]}, {"kind": "line", "params": [2, 13, 14, 13]}),
    ]
    out: List[cfg.ArchiveRecordS1] = []
    for i, st in enumerate(seen):
        out.append(cfg.ArchiveRecordS1(
            meaning_id=st.meaning_id, dim0=st.dim0_sub, dim0_super=st.dim0_super,
            dim1=st.dim1_val, dim2=st.dim2_val,
            slot_kinds=("picture", "string"), string_slots=(toks[i],),
            picture_primitives=(glyph_bank[i % 4],),
            payoff=2.65, cost=5.0, correct_dims=3, zipf_tier=st.zipf_tier,
        ))
    return out


def run_wave0_preflight(out_dir: Path, models: Sequence[str], is_dry_run: bool, resume: bool = False, seed: int = 2027) -> Dict[str, Any]:
    img_dir = out_dir / "rendered_pngs" / "wave0"
    img_dir.mkdir(parents=True, exist_ok=True)
    w0_path = out_dir / "wave0_preflight_summary.json"
    existing_models: Dict[str, Any] = {}
    if w0_path.exists():
        try:
            existing_models = json.loads(w0_path.read_text(encoding="utf-8")).get("models", {})
        except Exception:
            existing_models = {}

    alphabet = dcs.sample_alphabet(seed=seed, k=6)
    arch24 = _build_synthetic_24_archive("livelihood_exchange", alphabet)
    w64 = lw.build_sphere_64_world("livelihood_exchange", seed=seed)
    test4 = [s for s in w64 if not s.is_holdout][24:28]

    for mk in models:
        if resume and (not is_dry_run) and mk in existing_models and existing_models[mk].get("completed"):
            print(f"[Wave 0] Resume: {mk} already preflighted (cache={existing_models[mk]['prefix_cache_approved']})", flush=True)
            continue
        raw_p = out_dir / f"raw_wave0_{mk}.jsonl"
        if raw_p.exists():
            raw_p.unlink()

        print(f"\n[Wave 0 Preflight: {mk}] Testing exact Stage-1 24-archive prefix-cache parity (8 greedy calls) + 4 full 24-archive turns...", flush=True)
        with _make_runner(mk, raw_p, is_dry_run=is_dry_run, use_prefix_cache=False) as runner:
            # 1) 8-call greedy parity test on EXACT Stage-1 prefix-first 24-archive sender prompt
            if is_dry_run:
                parity_res = {"tested": False, "exact_match_rate": 1.0, "parity_diff_pp": 0.0, "steady_uncached_sec": 0.0, "steady_cached_sec": 0.0, "speedup_factor": 1.0}
            else:
                import mlx.core as mx
                import mlx_vlm
                from mlx_vlm import generate

                s_prompts, s_img_p = [], None
                for st in test4:
                    sp, sprims, _ = cfg.build_stage1_sender_prompt(
                        state=st, expanded=False, allowed_mode="hybrid", alphabet=alphabet, archive=arch24
                    )
                    s_prompts.append(sp)
                    if s_img_p is None:
                        s_img_p = cfg.stitch_stage1_canvas((), sprims, img_dir, f"w0_arch24_{mk}", dry_run_skip_png=False)

                unc_txt, unc_lat, cac_txt, cac_lat = [], [], [], []
                pcs, vfc = None, None
                rep_kw = {"repetition_penalty": 1.06} if mk == "qwen38_27b" else {}
                try:
                    def _safe_gen(fp_str: str, **extra_kw: Any) -> Any:
                        try:
                            return generate(runner.model, runner.processor, fp_str, image=[str(s_img_p)], max_tokens=220, temperature=0.0, verbose=False, **extra_kw)
                        except TypeError:
                            ek = dict(extra_kw)
                            ek.pop("repetition_penalty", None)
                            return generate(runner.model, runner.processor, fp_str, image=[str(s_img_p)], max_tokens=220, temperature=0.0, verbose=False, **ek)

                    for i, sp in enumerate(s_prompts):
                        fp = runner._format_prompt(pr18.SYSTEM_PROMPT_V18, sp, num_images=1)
                        mx.random.seed(seed + i)
                        t0 = time.perf_counter()
                        r = _safe_gen(fp, **rep_kw)
                        unc_lat.append(round(time.perf_counter() - t0, 4))
                        unc_txt.append(runner17.strip_thinking_blocks(str(getattr(r, "text", "") or "")))
                        p_gib_now = float(mx.get_peak_memory()) / (1024.0 ** 3)
                        runner.peak_memory_gib = max(runner.peak_memory_gib, round(p_gib_now, 3))
                        assert p_gib_now <= 41.0, f"Wave-0 parity uncached peak {p_gib_now:.2f} GiB > 41.0 GiB on {mk}"
                        runner17._safe_clear_cache(mx)

                    pcs = mlx_vlm.PromptCacheState()
                    vfc = mlx_vlm.VisionFeatureCache(max_size=8)
                    for i, sp in enumerate(s_prompts):
                        fp = runner._format_prompt(pr18.SYSTEM_PROMPT_V18, sp, num_images=1)
                        mx.random.seed(seed + i)
                        t0 = time.perf_counter()
                        r = _safe_gen(fp, prompt_cache_state=pcs, vision_cache=vfc, **rep_kw)
                        cac_lat.append(round(time.perf_counter() - t0, 4))
                        cac_txt.append(runner17.strip_thinking_blocks(str(getattr(r, "text", "") or "")))
                        p_gib_now = float(mx.get_peak_memory()) / (1024.0 ** 3)
                        runner.peak_memory_gib = max(runner.peak_memory_gib, round(p_gib_now, 3))
                        assert p_gib_now <= 41.0, f"Wave-0 parity cached peak {p_gib_now:.2f} GiB > 41.0 GiB on {mk}"
                        runner17._safe_clear_cache(mx)

                    matches = [int(a == b) for a, b in zip(unc_txt, cac_txt)]
                    em = eng._safe_mean(matches)
                    us = eng._safe_mean(unc_lat[1:])
                    cs = eng._safe_mean(cac_lat[1:])
                    parity_res = {
                        "tested": True, "exact_match_rate": em, "parity_diff_pp": round((1.0 - em) * 100.0, 4),
                        "uncached_lats_sec": unc_lat, "cached_lats_sec": cac_lat,
                        "steady_uncached_sec": us, "steady_cached_sec": cs,
                        "speedup_factor": round(us / cs, 3) if cs > 0 else 1.0,
                    }
                finally:
                    if vfc is not None:
                        try:
                            vfc.clear()
                        except Exception:
                            pass
                    pcs, vfc = None, None
                    gc.collect()
                    runner17._safe_clear_cache(mx)

            cache_ok = bool(parity_res.get("tested", False) and parity_res["parity_diff_pp"] == 0.0 and parity_res["speedup_factor"] >= 1.05)
            runner.use_prefix_cache = cache_ok

            # 2) 4 full 24-archive turns stress test (batched senders before receivers, verifying >= 90% parse & <= 41 GiB peak RAM!)
            stress_specs = [
                {
                    "turn_id": f"w0_stress_{mk}_{idx}",
                    "state": st,
                    "sender_archive": arch24,
                    "receiver_archive": arch24,
                    "seed": seed + 500 + idx * 7,
                    "jitter_seed": seed + 500 + idx * 11,
                }
                for idx, st in enumerate(test4)
            ]
            stress_turns = eng.execute_batched_comm_turns_s1(
                runner=runner, img_dir=img_dir, turn_specs=stress_specs,
                expanded=False, allowed_mode="hybrid", alphabet=alphabet, is_dry_run=is_dry_run,
            )
            sm = eng.summarize_turns_s1(stress_turns)
            peak_gib = runner.peak_memory_gib

        parse_passed = bool(sm["sender_parse_rate"] >= 0.90 and sm["receiver_parse_rate"] >= 0.90 and peak_gib <= 41.0)
        existing_models[mk] = {
            "completed": parse_passed,
            "model_key": mk,
            "peak_memory_gib": peak_gib,
            "prefix_cache_parity": parity_res,
            "prefix_cache_approved": cache_ok,
            "stress_24_archive_summary": sm,
            "stress_gate_passed": parse_passed,
            "raw_log_path": str(raw_p),
            "raw_log_sha256": cfg.sha256_file(raw_p),
        }
        print(
            f"[Wave 0: {mk}] peak={peak_gib:.2f} GiB | cache_parity={parity_res['parity_diff_pp']:.4f}pp "
            f"speedup={parity_res['speedup_factor']:.3f}x (approved={cache_ok}) | "
            f"24-arch sParse={sm['sender_parse_rate']:.2f} rParse={sm['receiver_parse_rate']:.2f} ACFail={sm['anti_cheat_fail_rate']:.2f} (gate={parse_passed})",
            flush=True,
        )
        cfg.atomic_write_json(w0_path, {
            "protocol_version": "route2_v18_stage1_wave0_preflight",
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "is_dry_run": bool(is_dry_run),
            "models": existing_models,
        })
        if (not is_dry_run) and (not parse_passed):
            raise RuntimeError(f"Wave-0 24-archive stress gate FAILED on {mk}: sParse={sm['sender_parse_rate']} rParse={sm['receiver_parse_rate']} peak={peak_gib}")
    return json.loads(w0_path.read_text(encoding="utf-8"))


# ---------------- Deferred Outsider Batch Pass (Single-Source-of-Truth from Committed Units + Crash-Safe) ----------------

def _wave_committed_unit_paths(wave_name: str, ckpt_dir: Path) -> List[Path]:
    if not ckpt_dir.exists():
        return []
    if wave_name == "wave1a":
        pats = ("e1_*_open_A.json", "e1_*_closed_C.json", "prior_*.json")
    elif wave_name == "wave1b":
        pats = ("e1_*_open_B.json",)
    elif wave_name == "wave2":
        pats = ("e2_*.json",)
    elif wave_name == "wave3":
        pats = ("e3_*.json",)
    else:
        pats = ()
    paths: List[Path] = []
    for pat in pats:
        for p in sorted(ckpt_dir.glob(pat)):
            if not p.name.endswith("_progress.json"):
                paths.append(p)
    return paths


def _flush_wave_outsiders(
    wave_name: str,
    out_dir: Path,
    img_dir: Path,
    models: Sequence[str],
    cache_flags: Dict[str, bool],
    is_dry_run: bool,
    resume: bool,
) -> int:
    """
    Constructs the authoritative outsider task list directly from committed atomic unit JSONs
    for `wave_name` (eliminating stale crashed-unit orphans and queue-deletion desync), writes an
    atomic manifest `deferred_outsider_queue_{wave_name}.jsonl`, and scores all pending tasks safely.
    """
    ckpt_dir = out_dir / "checkpoints"
    all_tasks: List[Dict[str, Any]] = []
    seen_q = set()
    for up in _wave_committed_unit_paths(wave_name, ckpt_dir):
        ud = json.loads(up.read_text(encoding="utf-8"))
        for t in ud.get("outsider_tasks", []):
            if t["task_id"] not in seen_q:
                all_tasks.append(t)
                seen_q.add(t["task_id"])

    q_path = out_dir / f"deferred_outsider_queue_{wave_name}.jsonl"
    tmp_q = q_path.with_name(q_path.name + ".tmp")
    with tmp_q.open("w", encoding="utf-8") as fq:
        for t in all_tasks:
            fq.write(json.dumps(t, ensure_ascii=False) + "\n")
        fq.flush()
        os.fsync(fq.fileno())
    os.replace(str(tmp_q), str(q_path))

    if not all_tasks:
        return 0

    res_path = out_dir / f"outsider_results_{wave_name}.jsonl"
    if (not resume) and set(models) == set(cfg.MODEL_ORDER) and res_path.exists():
        res_path.unlink()
    done_ids = set()
    if res_path.exists():
        for rec in cfg.safe_read_jsonl(res_path, truncate_corrupt_tail=True):
            if rec.get("task_id") in seen_q:
                done_ids.add(rec["task_id"])

    scored_now = 0
    for out_mk in models:
        pending = [t for t in all_tasks if t["outsider_model"] == out_mk and t["task_id"] not in done_ids]
        if not pending:
            continue
        raw_p = out_dir / f"raw_{wave_name}_outsider_{out_mk}.jsonl"
        print(f"[{wave_name} Outsider Pass: {out_mk}] Scoring {len(pending)} zero-archive heterogeneous-ViT reads...", flush=True)
        with _make_runner(out_mk, raw_p, is_dry_run=is_dry_run, use_prefix_cache=cache_flags.get(out_mk, False)) as runner:
            n_done = eng.run_deferred_outsider_batch(
                runner, out_mk, pending, img_dir, results_out_path=res_path,
                yield_check_fn=(None if is_dry_run else _check_yield_to_route1), is_dry_run=is_dry_run,
            )
        scored_now += n_done
    return scored_now


# ---------------- Waves 1A, 1B, 2, 3 ----------------

def run_wave1a(out_dir: Path, models: Sequence[str], cache_flags: Dict[str, bool], is_dry_run: bool, resume: bool, seed: int) -> None:
    """Wave 1A: Module FC (16 cells) + Epoch I open_A (16) + closed_C (16) + Prior Chains (8) + their outsider reads."""
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "rendered_pngs" / "wave1a"
    img_dir.mkdir(parents=True, exist_ok=True)
    y_fn = None if is_dry_run else _check_yield_to_route1

    for mk in models:
        need_units: List[str] = []
        for sp in cfg.SPHERE_ORDER:
            if not (resume and (ckpt_dir / f"fc_{mk}_{sp}.json").exists()):
                need_units.append(f"fc:{sp}")
            for arm in ("open_A", "closed_C"):
                if not (resume and (ckpt_dir / f"e1_{mk}_{sp}_{arm}.json").exists()):
                    need_units.append(f"e1:{sp}:{arm}")
        for sp in cfg.ROTATING_2SPHERES_BY_MODEL[mk]:
            if not (resume and (ckpt_dir / f"prior_{mk}_{sp}.json").exists()):
                need_units.append(f"prior:{sp}")
        if not need_units:
            print(f"[Wave 1A: {mk}] All units already checkpointed (resume skip).", flush=True)
            continue

        raw_p = out_dir / f"raw_wave1a_{mk}.jsonl"
        print(f"\n[Wave 1A: {mk}] Running {len(need_units)} units (cache={cache_flags.get(mk, False)})...", flush=True)
        with _make_runner(mk, raw_p, is_dry_run=is_dry_run, use_prefix_cache=cache_flags.get(mk, False)) as runner:
            for sp in cfg.SPHERE_ORDER:
                if y_fn is not None:
                    y_fn()
                fc_p = ckpt_dir / f"fc_{mk}_{sp}.json"
                if not (resume and fc_p.exists()):
                    res = eng.run_first_contact_cell(runner, mk, sp, img_dir, base_seed=seed, is_dry_run=is_dry_run)
                    cfg.assert_no_nan(res, res["unit_id"])
                    cfg.atomic_write_json(fc_p, res)
                    print(f"  [DONE] {res['unit_id']} pic_grad={res['modes']['picture_only']['summary']['depict_grad_d0_minus_d2']:+.3f}", flush=True)

                for arm in ("open_A", "closed_C"):
                    if y_fn is not None:
                        y_fn()
                    ep = ckpt_dir / f"e1_{mk}_{sp}_{arm}.json"
                    if not (resume and ep.exists()):
                        res = eng.run_epoch1_lineage(
                            runner, mk, sp, arm, img_dir, ckpt_dir, base_seed=seed, resume=resume, yield_check_fn=y_fn, is_dry_run=is_dry_run
                        )
                        cfg.assert_no_nan(res, res["unit_id"])
                        cfg.atomic_write_json(ep, res)
                        g6 = res["gen_summaries"]["gen_6"]["all_seen"]["mean_3dim_acc"]
                        print(f"  [DONE] {res['unit_id']} g6_seen={g6:.3f} osm_delta={res['osmelak_permutation_probe']['net_systematicity_delta']:+.3f}", flush=True)

            for sp in cfg.ROTATING_2SPHERES_BY_MODEL[mk]:
                if y_fn is not None:
                    y_fn()
                pp = ckpt_dir / f"prior_{mk}_{sp}.json"
                if not (resume and pp.exists()):
                    res = eng.run_epoch1_prior_chain(
                        runner, mk, sp, img_dir, ckpt_dir, base_seed=seed, resume=resume, yield_check_fn=y_fn, is_dry_run=is_dry_run
                    )
                    cfg.assert_no_nan(res, res["unit_id"])
                    cfg.atomic_write_json(pp, res)
                    print(f"  [DONE] {res['unit_id']} g6_seen={res['gen_summaries']['gen_6']['mean_3dim_acc']:.3f}", flush=True)

    _flush_wave_outsiders("wave1a", out_dir, img_dir, models, cache_flags, is_dry_run, resume)


def run_wave1b(out_dir: Path, models: Sequence[str], cache_flags: Dict[str, bool], is_dry_run: bool, resume: bool, seed: int) -> None:
    """Wave 1B: Epoch I independent sister open_B (16 lineages) + outsider reads -> unlocks all 16 disjoint pairs!"""
    ckpt_dir = out_dir / "checkpoints"
    img_dir = out_dir / "rendered_pngs" / "wave1b"
    img_dir.mkdir(parents=True, exist_ok=True)
    y_fn = None if is_dry_run else _check_yield_to_route1

    for mk in models:
        pending_sp = [sp for sp in cfg.SPHERE_ORDER if not (resume and (ckpt_dir / f"e1_{mk}_{sp}_open_B.json").exists())]
        if not pending_sp:
            print(f"[Wave 1B: {mk}] All open_B units already checkpointed.", flush=True)
            continue
        raw_p = out_dir / f"raw_wave1b_{mk}.jsonl"
        print(f"\n[Wave 1B: {mk}] Running {len(pending_sp)} independent open_B sister lineages...", flush=True)
        with _make_runner(mk, raw_p, is_dry_run=is_dry_run, use_prefix_cache=cache_flags.get(mk, False)) as runner:
            for sp in pending_sp:
                if y_fn is not None:
                    y_fn()
                ep = ckpt_dir / f"e1_{mk}_{sp}_open_B.json"
                res = eng.run_epoch1_lineage(
                    runner, mk, sp, "open_B", img_dir, ckpt_dir, base_seed=seed, resume=resume, yield_check_fn=y_fn, is_dry_run=is_dry_run
                )
                cfg.assert_no_nan(res, res["unit_id"])
                cfg.atomic_write_json(ep, res)
                print(f"  [DONE] {res['unit_id']} g6_seen={res['gen_summaries']['gen_6']['all_seen']['mean_3dim_acc']:.3f}", flush=True)

    _flush_wave_outsiders("wave1b", out_dir, img_dir, models, cache_flags, is_dry_run, resume)


def run_wave2(out_dir: Path, models: Sequence[str], cache_flags: Dict[str, bool], is_dry_run: bool, resume: bool, seed: int) -> None:
    """Wave 2: Epoch II 48 expansion branches (natural_128 / static_64 / scrambled_128) + outsider reads."""
    ckpt_dir = out_dir / "checkpoints"
    img_dir = out_dir / "rendered_pngs" / "wave2"
    img_dir.mkdir(parents=True, exist_ok=True)
    y_fn = None if is_dry_run else _check_yield_to_route1

    for mk in models:
        todo = []
        for sp in cfg.SPHERE_ORDER:
            for b_arm in ("natural_128", "static_64", "scrambled_128"):
                if not (resume and (ckpt_dir / f"e2_{mk}_{sp}_{b_arm}.json").exists()):
                    todo.append((sp, b_arm))
        if not todo:
            print(f"[Wave 2: {mk}] All 12 Epoch-II branches already checkpointed.", flush=True)
            continue
        raw_p = out_dir / f"raw_wave2_{mk}.jsonl"
        print(f"\n[Wave 2: {mk}] Running {len(todo)} Epoch-II expansion branches...", flush=True)
        with _make_runner(mk, raw_p, is_dry_run=is_dry_run, use_prefix_cache=cache_flags.get(mk, False)) as runner:
            for sp, b_arm in todo:
                if y_fn is not None:
                    y_fn()
                src_p = ckpt_dir / f"e1_{mk}_{sp}_open_A.json"
                assert src_p.exists(), f"Missing frozen Gen-6 open_A snapshot: {src_p}"
                frozen_a = json.loads(src_p.read_text(encoding="utf-8"))["frozen_gen6_snapshot"]
                res = eng.run_epoch2_branch(
                    runner, mk, sp, b_arm, frozen_a, img_dir, ckpt_dir, base_seed=seed, resume=resume, yield_check_fn=y_fn, is_dry_run=is_dry_run
                )
                cfg.assert_no_nan(res, res["unit_id"])
                cfg.atomic_write_json(ckpt_dir / f"{res['unit_id']}.json", res)
                rs = res["radical_swap_novel_chimera"]
                cs_str = "None" if rs["cond_switched_to_donor_super"] is None else f"{rs['cond_switched_to_donor_super']:.3f}"
                print(
                    f"  [DONE] {res['unit_id']} g10={res['gen_summaries']['gen_10']['mean_3dim_acc']:.3f} "
                    f"cond_swap={cs_str} (n_cond={rs['n_cond_unswapped_correct']})",
                    flush=True,
                )

    _flush_wave_outsiders("wave2", out_dir, img_dir, models, cache_flags, is_dry_run, resume)


def run_wave3(out_dir: Path, models: Sequence[str], cache_flags: Dict[str, bool], is_dry_run: bool, resume: bool, seed: int) -> None:
    """Wave 3: Epoch III 16 truly independent disjoint sister pairs (48 contact + 8 scrambled donor nulls = 56 branches)."""
    ckpt_dir = out_dir / "checkpoints"
    img_dir = out_dir / "rendered_pngs" / "wave3"
    img_dir.mkdir(parents=True, exist_ok=True)
    y_fn = None if is_dry_run else _check_yield_to_route1

    for mk in models:
        todo = []
        for sp in cfg.SPHERE_ORDER:
            for c_arm in ("symmetric_trade", "asymmetric_borrowing", "strings_only_contact"):
                if not (resume and (ckpt_dir / f"e3_{mk}_{sp}_{c_arm}.json").exists()):
                    todo.append((sp, c_arm))
        for sp in cfg.ROTATING_2SPHERES_BY_MODEL[mk]:
            if not (resume and (ckpt_dir / f"e3_{mk}_{sp}_scrambled_donor_null.json").exists()):
                todo.append((sp, "scrambled_donor_null"))
        if not todo:
            print(f"[Wave 3: {mk}] All 14 Epoch-III contact branches already checkpointed.", flush=True)
            continue
        raw_p = out_dir / f"raw_wave3_{mk}.jsonl"
        print(f"\n[Wave 3: {mk}] Running {len(todo)} Epoch-III contact branches...", flush=True)
        with _make_runner(mk, raw_p, is_dry_run=is_dry_run, use_prefix_cache=cache_flags.get(mk, False)) as runner:
            for sp, c_arm in todo:
                if y_fn is not None:
                    y_fn()
                src_a = ckpt_dir / f"e1_{mk}_{sp}_open_A.json"
                src_b = ckpt_dir / f"e1_{mk}_{sp}_open_B.json"
                assert src_a.exists() and src_b.exists(), f"Missing disjoint sister snapshots: {src_a} / {src_b}"
                frozen_a = json.loads(src_a.read_text(encoding="utf-8"))["frozen_gen6_snapshot"]
                frozen_b = json.loads(src_b.read_text(encoding="utf-8"))["frozen_gen6_snapshot"]
                res = eng.run_epoch3_contact_branch(
                    runner, mk, sp, c_arm, frozen_a, frozen_b, img_dir, ckpt_dir, base_seed=seed, resume=resume, yield_check_fn=y_fn, is_dry_run=is_dry_run
                )
                cfg.assert_no_nan(res, res["unit_id"])
                cfg.atomic_write_json(ckpt_dir / f"{res['unit_id']}.json", res)
                print(
                    f"  [DONE] {res['unit_id']} g7_bridge_a2b={res['gen7_zero_shot_bridge']['a_to_b_3dim']:.3f} "
                    f"g10_recomb={res['gen10_unseen_recomb']['all_16']['mean_3dim_acc']:.3f}",
                    flush=True,
                )

    _flush_wave_outsiders("wave3", out_dir, img_dir, models, cache_flags, is_dry_run, resume)


def main() -> None:
    def _handle_sigterm(signum, frame):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    parser = argparse.ArgumentParser(description="Route 2 v18 Stage-1 Formal Experiment Orchestrator")
    mg = parser.add_mutually_exclusive_group(required=True)
    mg.add_argument("--dry-run-cpu", action="store_true")
    mg.add_argument("--live-gpu", action="store_true")
    parser.add_argument("--wave", choices=["0", "1a", "1b", "2", "3", "all"], required=True)
    parser.add_argument("--models", nargs="+", default=list(cfg.MODEL_ORDER))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    out_dir = cfg.DRY_RUN_DIR if args.dry_run_cpu else cfg.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    waves = ["0", "1a", "1b", "2", "3"] if args.wave == "all" else [args.wave]
    print(f"[Stage-1 v18] mode={'DRY_RUN_CPU' if args.dry_run_cpu else 'LIVE_GPU'} waves={waves} models={args.models}", flush=True)

    for w in waves:
        if w == "0":
            run_wave0_preflight(out_dir, args.models, is_dry_run=args.dry_run_cpu, resume=args.resume, seed=args.seed)
        else:
            cache_flags = _load_prefix_cache_flags(out_dir)
            if w == "1a":
                run_wave1a(out_dir, args.models, cache_flags, is_dry_run=args.dry_run_cpu, resume=args.resume, seed=args.seed)
            elif w == "1b":
                run_wave1b(out_dir, args.models, cache_flags, is_dry_run=args.dry_run_cpu, resume=args.resume, seed=args.seed)
            elif w == "2":
                run_wave2(out_dir, args.models, cache_flags, is_dry_run=args.dry_run_cpu, resume=args.resume, seed=args.seed)
            elif w == "3":
                run_wave3(out_dir, args.models, cache_flags, is_dry_run=args.dry_run_cpu, resume=args.resume, seed=args.seed)
            summary = stats_mod.aggregate_stage1(out_dir, write_macros=(not args.dry_run_cpu))
            print(
                f"[Stage-1 Wave {w} Aggregated] completed_nominal={summary['call_accounting']['completed_total_nominal']:,} / "
                f"{summary['call_accounting']['expected_total_nominal']:,} (exact_match={summary['call_accounting']['exact_budget_match']})",
                flush=True,
            )

    print(f"\n[Stage-1 v18] FINISHED waves={waves} in {time.perf_counter() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
