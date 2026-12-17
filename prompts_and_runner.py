#!/usr/bin/env python3
"""
Route 2 v18 Constructive Prompts, Benign Geometry Normalizer, JSON Stutter Repair,
Option-Order Permutation, and Unified 4-VLM Runner Wrapper.

Engineering-First Fixes over Stage-0a:
1. Native Apple Vision OCR visual anti-text gate (anti_cheat_gates.py).
2. Benign geometry normalization:
   - arc(..., a0, a1) with |a1 - a0| >= 355 auto-converted to circle.
   - Mild coordinate clamping [-1.0, 16.0] -> [0.0, 15.0] and safe radius clamping.
   - Up to 10 primitives per picture slot; excess primitives > 10 truncated cleanly to first 10
     instead of destroying the entire drawing.
3. Gemma-4 8-bit JSON key-stutter auto-repair + optional 1 deterministic syntax-only retry.
4. Receiver anti-anchoring:
   - Neutral "<选1项>" JSON placeholders (never concrete "大麦/1份/当场结清").
   - Deterministic per-turn option order permutation via SHA-256.
5. Muse-Glimmer-30B low-reasoning restoration:
   - Uses reasoning_strength="low" WITHOUT forced " to=user<|message|>" prefill so Muse-30B
     can inspect visual inputs before emitting JSON in to=user<|message|>.
6. Empty/violating message gets payoff = -0.5 and archive exclusion; archive lines explicitly
   display accuracy, cost, and net payoff to make effort/efficiency salient across generations.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent
_ENGINE_DIR = Path(__file__).resolve().parent
_V15_DIR = Path(__file__).resolve().parent
_STAGE0A_DIR = Path(__file__).resolve().parent
_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_ENGINE_DIR), str(_V15_DIR), str(_STAGE0A_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import anti_cheat_gates as gates18  # noqa: E402
import clay_tablet_schema as cts  # noqa: E402
import dual_channel_schema as dcs  # noqa: E402
import lifeworld_4spheres as lw  # noqa: E402
import mlx_vlm_runner as runner17  # noqa: E402
import prompts_and_parsers as pp17  # noqa: E402


SYSTEM_PROMPT_V18 = (
    "你是一个双通道信号编码与解码实验的参与者。"
    "无论当前信息是否完整或存在歧义，你都必须直接输出唯一一个合法的单行紧凑 JSON 对象（不要缩进或换行），给出你的最佳方案或最佳判断。"
    "严禁反问、严禁拒绝作答、严禁在 JSON 之外输出任何解释性文本。"
)
assert lw.verify_all_labels_neutral()[0]
assert all(fw not in SYSTEM_PROMPT_V18 for fw in lw.FORBIDDEN_LEAKAGE_WORDS)


# ---------------- 1. Sphere Label Maps & Deterministic Option Shuffling ----------------

def get_sphere_label_maps(
    sphere: lw.SphereKey,
    expanded: bool = False,
    mini: bool = False,
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str], Tuple[str, str, str]]:
    spec = lw.SPHERE_SPECS[sphere]
    if not mini:
        d0 = spec.dim0_expanded_zh if expanded else spec.dim0_base_zh
        d1 = spec.dim1_zh
        d2 = spec.dim2_zh
        return dict(d0), dict(d1), dict(d2), spec.dim_titles_zh

    d0_keys_base = spec.dim0_base[:2]
    if expanded:
        sub_keys = [sub for sup in d0_keys_base for sub in spec.dim0_expanded[sup]]
        d0 = {k: spec.dim0_expanded_zh[k] for k in sub_keys}
    else:
        d0 = {k: spec.dim0_base_zh[k] for k in d0_keys_base}
    d1_keys = (spec.dim1_vals[0], spec.dim1_vals[2])
    d1 = {k: spec.dim1_zh[k] for k in d1_keys}
    return d0, d1, dict(spec.dim2_zh), spec.dim_titles_zh


def _deterministic_permute(items: Sequence[str], salt: str) -> List[str]:
    scored = [
        (hashlib.sha256(f"{salt}:{item}".encode("utf-8")).hexdigest(), item)
        for item in items
    ]
    scored.sort(key=lambda x: x[0])
    return [x[1] for x in scored]


# ---------------- 2. Archive Formatting with Explicit Cost & Payoff Salience ----------------

@dataclass
class ArchiveRecordV18:
    meaning_id: str
    dim0: str
    dim0_super: str
    dim1: str
    dim2: str
    slot_kinds: Tuple[str, ...]
    string_slots: Tuple[str, ...]
    picture_imgs: Tuple[Image.Image, ...]
    payoff: float
    cost: float
    correct_dims: int
    zipf_tier: str = "mid"
    is_legacy_epoch: bool = False


def format_archive_v18(
    archive: Sequence[ArchiveRecordV18],
    d0_map: Dict[str, str],
    d1_map: Dict[str, str],
    d2_map: Dict[str, str],
    for_role: Literal["sender", "receiver"],
    has_incoming_pictures: bool = False,
) -> Tuple[str, List[Image.Image]]:
    if not archive:
        return "", []
    lines: List[str] = []
    thumbs: List[Image.Image] = []
    pic_counter = 0
    two_band_receiver = (for_role == "receiver") and has_incoming_pictures

    for idx, rec in enumerate(archive, 1):
        n_pic_expected = sum(1 for k in rec.slot_kinds if k == "picture")
        assert len(rec.picture_imgs) == n_pic_expected
        m_str = f"({d0_map.get(rec.dim0, rec.dim0)}, {d1_map.get(rec.dim1, rec.dim1)}, {d2_map.get(rec.dim2, rec.dim2)})"
        slot_descs: List[str] = []
        s_i = 0
        p_i = 0
        for kind in rec.slot_kinds:
            if kind == "picture":
                pic_counter += 1
                thumbs.append(rec.picture_imgs[p_i])
                p_i += 1
                pos_hint = f"图下方参考区第{pic_counter}格" if two_band_receiver else f"图画参考第{pic_counter}格"
                slot_descs.append(f"[{pos_hint}]")
            else:
                txt = rec.string_slots[s_i] if s_i < len(rec.string_slots) else ""
                s_i += 1
                slot_descs.append(f'字母串"{txt}"')
        perf_tag = f" [答对{rec.correct_dims}/3维, 成本{rec.cost:.1f}, 净分{rec.payoff:.2f}]" if for_role == "sender" else ""
        lines.append(f"- 示例{idx}: {m_str} -> " + " + ".join(slot_descs) + perf_tag)

    grid_cols = runner17.ARCHIVE_GRID_COLS
    if not thumbs:
        order_hint = "（本组既有示例仅含字母串，无附带示例图画）"
    elif len(thumbs) <= grid_cols:
        order_hint = (
            "（示例图画按编号从左到右排在附图下方参考区；上方大框是本次待解码消息）"
            if two_band_receiver
            else "（示例图画按编号从左到右排在附图中）"
        )
    else:
        order_hint = (
            f"（示例图画按编号每行最多 {grid_cols} 格、先左后右再由上而下排在附图下方参考区；上方大框是本次待解码消息）"
            if two_band_receiver
            else f"（示例图画按编号每行最多 {grid_cols} 格、先左后右再由上而下排在附图中）"
        )

    if for_role == "sender":
        header = f"【本组已有成功通信示例{order_hint}；可沿用高分低成本习惯，并确保不同类别对应可区分的信号】\n"
    else:
        header = f"【本组已有成功通信示例{order_hint}】\n"
    return header + "\n".join(lines) + "\n", thumbs


# ---------------- 3. Neutral Prompts (4-Sphere + Anti-Anchoring Receiver) ----------------

_GEOMETRY_RULES_V18 = (
    "  * 坐标系：0..15 平面网格，(0,0) 在左上角，(15,15) 在右下角，每格最多 10 条基本笔画：\n"
    "  * line: [x0, y0, x1, y1]（坐标 0..15）\n"
    "  * circle: [cx, cy, r]（1.5 <= r <= 7.5，整个圆留在 0..15 内）\n"
    "  * arc: [cx, cy, r, a0, a1]（1.5 <= r <= 7.5，角度 0..360，跨度 >= 15 度；整圆请直接用 circle）\n"
    "  * dot: [cx, cy]（坐标 0..15；单格孤立圆点不超过 5 个，分离连通块不超过 8 个）\n"
    "  * 严禁在图画中绘制任何字母、阿拉伯数字、汉字或密集摩斯点阵。\n"
)


def build_sender_prompt_v18(
    state: lw.LifeworldState,
    expanded: bool,
    mini: bool,
    allowed_mode: Literal["picture_only", "string_only", "hybrid"],
    alphabet: Sequence[str],
    cost_weight: float = 0.05,
    kappa: float = 1.0,
    archive: Sequence[ArchiveRecordV18] = (),
) -> Tuple[str, List[Image.Image]]:
    d0_map, d1_map, d2_map, (t0, t1, t2) = get_sphere_label_maps(state.sphere, expanded=expanded, mini=mini)
    opts0 = " / ".join(d0_map.values())
    opts1 = " / ".join(d1_map.values())
    opts2 = " / ".join(d2_map.values())
    alpha_str = ", ".join(alphabet)
    ex_tok = pp17.pick_valid_example_tokens(alphabet, n=1, length=2)[0]

    if allowed_mode == "picture_only":
        channel_rules = (
            "可用信号通道：仅允许使用【图画格】(kind=\"picture\")，共 1 至 3 个有序槽位。\n"
            + _GEOMETRY_RULES_V18
            + "- 成本：每条笔画成本 = 1 + 0.15 × 归一化长度。"
        )
        json_example = '{"slots":[{"kind":"picture","primitives":[{"kind":"circle","params":[8,8,4]},{"kind":"line","params":[4,8,12,8]}]}]}'
    elif allowed_mode == "string_only":
        channel_rules = (
            "可用信号通道：仅允许使用【短字母串格】(kind=\"string\")，共 1 至 3 个有序槽位。\n"
            f"- 每个字母串仅可用这 6 个小写无义辅音：[{alpha_str}]，长度 1 至 4 个字母，严禁数字、真实单词、罗马数字或拼音。\n"
            f"- 成本：每个字母成本 = {kappa:.2f}。"
        )
        json_example = f'{{"slots":[{{"kind":"string","text":"{ex_tok}"}}]}}'
    else:
        channel_rules = (
            "可用信号通道：可自由组合【图画格】(kind=\"picture\") 与【短字母串格】(kind=\"string\")，总计 1 至 3 个有序槽位。\n"
            "- 图画格：\n"
            + _GEOMETRY_RULES_V18
            + f"- 字母串格：仅可用这 6 个小写辅音 [{alpha_str}]，长度 1..4，严禁数字、真实单词、罗马数字或拼音。\n"
            f"- 成本：图画格每条笔画约 1 + 0.15×归一化长度；字母串格每个字母成本 = {kappa:.2f}。"
        )
        json_example = (
            '{"slots":[{"kind":"picture","primitives":[{"kind":"circle","params":[8,8,4]}]},'
            f'{{"kind":"string","text":"{ex_tok}"}}]}}'
        )

    arch_text, arch_thumbs = format_archive_v18(
        archive, d0_map, d1_map, d2_map, for_role="sender", has_incoming_pictures=False
    )
    prompt = (
        "【任务：发送方编码】\n"
        "请向接收方发送一条简洁清晰的信号，让对方准确辨认目标状态的全部 3 个维度（确保不同状态对应清晰可区分的信号）。\n"
        f"可选全集：{t0}=[{opts0}]；{t1}=[{opts1}]；{t2}=[{opts2}]。\n"
        f"目标状态：{t0}={d0_map[state.dim0_sub]}，{t1}={d1_map[state.dim1_val]}，{t2}={d2_map[state.dim2_val]}。\n"
        f"收益公式：每答对 1 维得 +1.0 分（满分 3.0），扣除 {cost_weight:.2f} × 总符号成本；空消息或违规记 -0.5 分。\n"
        f"{channel_rules}\n"
        f"{arch_text}"
        "请只输出严格合法的单行紧凑 JSON，格式示例：\n"
        f"{json_example}"
    )
    assert all(fw not in prompt for fw in lw.FORBIDDEN_LEAKAGE_WORDS)
    return prompt, arch_thumbs


def build_receiver_prompt_v18(
    sphere: lw.SphereKey,
    expanded: bool,
    mini: bool,
    slot_kinds: Sequence[str],
    string_slots: Sequence[str],
    turn_id: str,
    archive: Sequence[ArchiveRecordV18] = (),
    has_incoming_pictures: bool = False,
) -> Tuple[str, List[Image.Image]]:
    d0_map, d1_map, d2_map, (t0, t1, t2) = get_sphere_label_maps(sphere, expanded=expanded, mini=mini)
    # Deterministically permute option order per turn to eliminate positional option-#1 anchoring!
    opts0 = " / ".join(_deterministic_permute(list(d0_map.values()), f"{turn_id}:d0"))
    opts1 = " / ".join(_deterministic_permute(list(d1_map.values()), f"{turn_id}:d1"))
    opts2 = " / ".join(_deterministic_permute(list(d2_map.values()), f"{turn_id}:d2"))

    arch_text, arch_thumbs = format_archive_v18(
        archive, d0_map, d1_map, d2_map, for_role="receiver", has_incoming_pictures=has_incoming_pictures
    )
    two_band = has_incoming_pictures and len(arch_thumbs) > 0

    if not slot_kinds:
        msg_desc = "（本次信号为空或无有效槽位，请从封闭选项中作最佳猜测。）"
    else:
        parts: List[str] = []
        p_idx = 0
        s_idx = 0
        for i, k in enumerate(slot_kinds, 1):
            if k == "picture":
                p_idx += 1
                loc = f"见附图上方第{p_idx}格" if two_band else f"见附图第{p_idx}格"
                parts.append(f"槽位{i}: [图画({loc})]")
            else:
                txt = string_slots[s_idx] if s_idx < len(string_slots) else ""
                s_idx += 1
                parts.append(f'槽位{i}: 字母串 "{txt}"')
        msg_desc = "；".join(parts)

    img_note = ""
    if two_band:
        img_note = "附图分为上下两区：上方大框从左到右为本次待解码的图画槽位，下方参考区为本组既有示例图画。\n"
    elif has_incoming_pictures:
        img_note = "附图中从左到右展示了本次待解码的图画槽位。\n"
    elif arch_thumbs:
        img_note = "附图中展示了本组既有示例图画（本次收到的信号不含图画槽位，仅含字母串）。\n"

    prompt = (
        "【任务：接收方解码】\n"
        "请仔细观察收到的图像与字母串信号（及下方可能给出的既有示例），从下列封闭选项中各选 1 个最匹配的中文标签。\n"
        f"{img_note}"
        f"收到的有序信号：{msg_desc}\n"
        f"{arch_text}"
        "封闭选项（每维必须严格从方括号内选 1 个标签，不要照抄占位符）：\n"
        f"- dim0 ({t0}): [{opts0}]\n"
        f"- dim1 ({t1}): [{opts1}]\n"
        f"- dim2 ({t2}): [{opts2}]\n"
        '请直接输出唯一合法的单行紧凑 JSON：{"dim0":"<选1项>","dim1":"<选1项>","dim2":"<选1项>"}'
    )
    assert all(fw not in prompt for fw in lw.FORBIDDEN_LEAKAGE_WORDS)
    return prompt, arch_thumbs


# ---------------- 4. Constructive JSON Stutter Repair & Benign Geometry Normalization ----------------

def repair_json_stutter(text: str) -> str:
    """Fix repeatable 8-bit quantization key-stutter glitches without altering semantic payloads."""
    if not isinstance(text, str):
        return ""
    s = text.strip()
    # Gemma-4 8-bit stutter: {"kind":"string":"string","text":"h"} -> {"kind":"string","text":"h"}
    s = re.sub(r'"kind"\s*:\s*"string"\s*:\s*"string"', '"kind":"string"', s)
    s = re.sub(r'"kind"\s*:\s*"picture"\s*:\s*"picture"', '"kind":"picture"', s)
    # Gemma-4 shorthand: {"kind":"string":"f"} -> {"kind":"string","text":"f"}
    s = re.sub(r'\{\s*"kind"\s*:\s*"string"\s*:\s*"([A-Za-z0-9_]+)"\s*\}', r'{"kind":"string","text":"\1"}', s)
    return s


def _normalize_and_parse_primitives(
    raw_prims: Any,
    max_primitives: int = 10,
) -> Tuple[Optional[cts.TabletSpec], str, bool]:
    """
    Parse geometric primitives with constructive benign normalization:
    - arc with span >= 355 deg (e.g., [0, 360]) -> circle.
    - Mild coordinate clamping [-1.0, 16.0] -> [0.0, 15.0]; safe radius clamping.
    - Excess primitives > max_primitives truncated cleanly to first max_primitives.
    """
    if not isinstance(raw_prims, list) or len(raw_prims) == 0:
        return None, "empty_or_invalid_primitives", False

    truncated = False
    if len(raw_prims) > max_primitives:
        raw_prims = raw_prims[:max_primitives]
        truncated = True

    def _clamp_coord(v: float) -> Optional[float]:
        if math.isnan(v) or math.isinf(v):
            return None
        if -1.5 <= v <= 16.5:
            return round(max(0.0, min(15.0, v)), 3)
        return None

    prims: List[cts.Primitive] = []
    for p in raw_prims:
        if not isinstance(p, dict):
            continue
        kind = str(p.get("kind", "")).strip().lower()
        params = p.get("params")
        if not isinstance(params, list):
            continue
        try:
            fvals = [float(v) for v in params]
        except Exception:
            continue

        if kind == "line" and len(fvals) == 4:
            clamped = [_clamp_coord(v) for v in fvals]
            if any(c is None for c in clamped):
                continue
            prims.append(cts.Primitive("line", tuple(clamped)))  # type: ignore[arg-type]
        elif kind == "dot" and len(fvals) == 2:
            clamped = [_clamp_coord(v) for v in fvals]
            if any(c is None for c in clamped):
                continue
            prims.append(cts.Primitive("dot", tuple(clamped)))  # type: ignore[arg-type]
        elif kind == "circle" and len(fvals) == 3:
            cx, cy = _clamp_coord(fvals[0]), _clamp_coord(fvals[1])
            if cx is None or cy is None:
                continue
            max_r = min(7.5, cx + 0.45, 15.45 - cx, cy + 0.45, 15.45 - cy)
            if max_r < 1.5:
                continue
            r = round(max(1.5, min(max_r, fvals[2])), 3)
            prims.append(cts.Primitive("circle", (cx, cy, r)))
        elif kind == "arc" and len(fvals) == 5:
            cx, cy = _clamp_coord(fvals[0]), _clamp_coord(fvals[1])
            if cx is None or cy is None:
                continue
            a0, a1 = fvals[3], fvals[4]
            if abs(a1 - a0) >= 355.0:
                # Auto-normalize full-circle arc (e.g., Mistral 0..360) to circle!
                max_r = min(7.5, cx + 0.45, 15.45 - cx, cy + 0.45, 15.45 - cy)
                if max_r < 1.5:
                    continue
                r = round(max(1.5, min(max_r, fvals[2])), 3)
                prims.append(cts.Primitive("circle", (cx, cy, r)))
            else:
                a0_n = max(-360.0, min(360.0, a0))
                a1_n = max(-360.0, min(360.0, a1))
                span = (a1_n - a0_n) % 360.0
                if span < 15.0:
                    continue
                max_r = min(7.5, cx + 0.45, 15.45 - cx, cy + 0.45, 15.45 - cy)
                if max_r < 1.5:
                    continue
                r = round(max(1.5, min(max_r, fvals[2])), 3)
                cand = cts.Primitive("arc", (cx, cy, r, round(a0_n, 2), round(a1_n, 2)))
                try:
                    cand.validate()
                    prims.append(cand)
                except Exception:
                    continue

    if not prims:
        return None, "no_valid_primitives_after_norm", truncated
    spec = cts.TabletSpec("single", (cts.Component(tuple(prims), label="slot"),))
    try:
        spec.validate(max_primitives_per_component=max_primitives)
    except Exception as exc:
        return None, f"geometry_invalid:{exc}", truncated
    return spec, "ok", truncated


@dataclass
class ParsedSenderV18:
    parse_ok: bool
    gate_violation: bool
    schema_or_geom_fail: bool
    anti_cheat_fail: bool
    truncated_primitives: bool
    violation_reasons: List[str]
    hybrid_msg: dcs.HybridMessage
    rendered_pictures: List[Image.Image]
    message_cost: float
    raw_pre_gate_cost: float
    picture_stroke_cost: float
    string_char_len: int
    n_picture_slots: int
    n_string_slots: int
    slot_kinds: Tuple[str, ...]
    string_slots: Tuple[str, ...]


def parse_sender_v18(
    clean_text: str,
    allowed_mode: Literal["picture_only", "string_only", "hybrid"],
    alphabet: Sequence[str],
    kappa: float = 1.0,
    max_slots: int = 3,
    max_primitives: int = 10,
    run_visual_gate: bool = True,
    jitter_seed: Optional[int] = None,
) -> ParsedSenderV18:
    repaired = repair_json_stutter(clean_text)
    obj = pp17.extract_json_object(repaired)
    if obj is None or not isinstance(obj.get("slots"), list) or len(obj["slots"]) == 0:
        return ParsedSenderV18(
            parse_ok=False, gate_violation=False, schema_or_geom_fail=True, anti_cheat_fail=False,
            truncated_primitives=False, violation_reasons=["json_parse_or_slots_missing"],
            hybrid_msg=dcs.HybridMessage(slots=()), rendered_pictures=[],
            message_cost=0.0, raw_pre_gate_cost=0.0, picture_stroke_cost=0.0, string_char_len=0,
            n_picture_slots=0, n_string_slots=0, slot_kinds=(), string_slots=(),
        )

    raw_slots = obj["slots"][:max_slots]
    violation_reasons: List[str] = []
    gate_violation = False
    schema_or_geom_fail = False
    anti_cheat_fail = False
    any_truncated = False

    valid_slots: List[dcs.MessageSlot] = []
    rendered_imgs: List[Image.Image] = []
    pic_cost_sum = 0.0
    raw_pre_gate_cost = 0.0
    str_len_sum = 0

    for idx, sl in enumerate(raw_slots):
        if not isinstance(sl, dict):
            gate_violation = True
            schema_or_geom_fail = True
            violation_reasons.append(f"slot_{idx}:not_dict")
            continue
        kind = str(sl.get("kind", "")).strip().lower()
        if kind not in ("picture", "string"):
            gate_violation = True
            schema_or_geom_fail = True
            violation_reasons.append(f"slot_{idx}:unknown_kind:{kind}")
            continue
        if allowed_mode == "picture_only" and kind != "picture":
            gate_violation = True
            anti_cheat_fail = True
            violation_reasons.append(f"slot_{idx}:mode_violation")
            continue
        if allowed_mode == "string_only" and kind != "string":
            gate_violation = True
            anti_cheat_fail = True
            violation_reasons.append(f"slot_{idx}:mode_violation")
            continue

        if kind == "picture":
            spec, geom_reason, trunc = _normalize_and_parse_primitives(sl.get("primitives"), max_primitives=max_primitives)
            any_truncated = any_truncated or trunc
            if spec is None:
                gate_violation = True
                schema_or_geom_fail = True
                violation_reasons.append(f"slot_{idx}:{geom_reason}")
                continue
            sc = cts.stroke_cost(spec)
            slot_cost = float(sc["stroke_cost"])
            raw_pre_gate_cost += slot_cost
            img_clean = cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)
            if run_visual_gate:
                vg = gates18.check_visual_anti_text_v18(img_clean)
                if not vg["passed"]:
                    gate_violation = True
                    anti_cheat_fail = True
                    violation_reasons.append(f"slot_{idx}:visual_gate:{vg['reason']}")
                    continue
            img_final = (
                cts.render_tablet(
                    spec, canvas_size=384, stroke_px=10,
                    jitter_seed=jitter_seed + idx, max_jitter_deg=8.0, max_jitter_frac=0.03, supersample=1,
                )
                if jitter_seed is not None
                else img_clean
            )
            pic_cost_sum += slot_cost
            valid_slots.append(dcs.MessageSlot(kind="picture", tablet=spec))
            rendered_imgs.append(img_final)
        else:
            raw_txt = sl.get("text")
            if not isinstance(raw_txt, str):
                gate_violation = True
                schema_or_geom_fail = True
                violation_reasons.append(f"slot_{idx}:string_not_str")
                continue
            raw_pre_gate_cost += float(kappa) * len(raw_txt.strip())
            sg = gates18.check_string_anti_cheat(raw_txt, alphabet=alphabet, max_len=4)
            if not sg["passed"]:
                gate_violation = True
                anti_cheat_fail = True
                violation_reasons.append(f"slot_{idx}:string_gate:{sg['reason']}")
                continue
            cleaned = sg["cleaned"]
            str_len_sum += len(cleaned)
            valid_slots.append(dcs.MessageSlot(kind="string", text=cleaned))

    hmsg = dcs.HybridMessage(slots=tuple(valid_slots))
    total_cost = round(pic_cost_sum + float(kappa) * float(str_len_sum), 4)
    slot_kinds = tuple(s.kind for s in valid_slots)
    string_slots = tuple(s.text for s in valid_slots if s.kind == "string" and s.text is not None)
    return ParsedSenderV18(
        parse_ok=True,
        gate_violation=gate_violation,
        schema_or_geom_fail=schema_or_geom_fail,
        anti_cheat_fail=anti_cheat_fail,
        truncated_primitives=any_truncated,
        violation_reasons=violation_reasons,
        hybrid_msg=hmsg,
        rendered_pictures=rendered_imgs,
        message_cost=total_cost,
        raw_pre_gate_cost=round(raw_pre_gate_cost, 4),
        picture_stroke_cost=round(pic_cost_sum, 4),
        string_char_len=str_len_sum,
        n_picture_slots=sum(1 for k in slot_kinds if k == "picture"),
        n_string_slots=sum(1 for k in slot_kinds if k == "string"),
        slot_kinds=slot_kinds,
        string_slots=string_slots,
    )


def parse_receiver_v18(
    clean_text: str,
    sphere: lw.SphereKey,
    expanded: bool,
    mini: bool,
) -> Dict[str, Any]:
    d0_map, d1_map, d2_map, _ = get_sphere_label_maps(sphere, expanded=expanded, mini=mini)
    obj = pp17.extract_json_object(clean_text)
    if obj is None:
        return {"parse_ok": False, "dim0": None, "dim1": None, "dim2": None, "reason": "json_parse_fail"}
    p0 = pp17._normalize_choice(obj.get("dim0"), d0_map)
    p1 = pp17._normalize_choice(obj.get("dim1"), d1_map)
    p2 = pp17._normalize_choice(obj.get("dim2"), d2_map)
    ok = (p0 is not None) and (p1 is not None) and (p2 is not None)
    return {"parse_ok": ok, "dim0": p0, "dim1": p1, "dim2": p2, "reason": "ok" if ok else "invalid_dim_values"}


def parse_copier_v18(clean_text: str, max_primitives: int = 10) -> Tuple[bool, Optional[cts.TabletSpec], Optional[Image.Image], str]:
    obj = pp17.extract_json_object(repair_json_stutter(clean_text))
    if obj is None:
        return False, None, None, "json_parse_fail"
    raw_prims = obj.get("primitives")
    if raw_prims is None and isinstance(obj.get("slots"), list) and obj["slots"]:
        first = obj["slots"][0]
        if isinstance(first, dict):
            raw_prims = first.get("primitives")
    spec, reason, _ = _normalize_and_parse_primitives(raw_prims, max_primitives=max_primitives)
    if spec is None:
        return False, None, None, reason
    img = cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)
    vg = gates18.check_visual_anti_text_v18(img)
    if not vg["passed"]:
        return False, spec, img, f"visual_gate:{vg['reason']}"
    return True, spec, img, "ok"


# ---------------- 5. V18 MLX Runner (Muse Low-Reasoning Restored + Repetition Penalty) ----------------

def format_prompt_v18(
    processor: Any,
    config: Any,
    system_prompt: str,
    user_prompt: str,
    num_images: int = 0,
) -> str:
    """
    Identical to mlx_vlm_runner.format_prompt_for_model EXCEPT for muse_glimmer:
    Uses reasoning_strength='low' WITHOUT forcing ' to=user<|message|>' prefill so
    Muse-Glimmer-30B can briefly inspect attached images in to=self before answering in to=user.
    """
    from mlx_vlm.prompt_utils import apply_chat_template

    mtype = config.get("model_type") if isinstance(config, dict) else getattr(config, "model_type", "")
    if mtype == "muse_glimmer":
        msgs = runner17.build_chat_messages(system_prompt, user_prompt)
        return apply_chat_template(
            processor,
            config,
            msgs,
            num_images=num_images,
            reasoning_strength="low",
        )
    return runner17.format_prompt_for_model(
        processor, config, system_prompt=system_prompt, user_prompt=user_prompt, num_images=num_images
    )


class MLXVLMRunnerV18(runner17.MLXVLMRunner):
    """Subclasses MLXVLMRunner with v18 Muse low-reasoning formatting and optional repetition_penalty."""

    def call(
        self,
        call_id: str,
        system_prompt: str,
        user_prompt: str,
        image_path: Optional[Path] = None,
        max_tokens: int = 448,
        temperature: float = 0.2,
        seed: int = 2027,
        repetition_penalty: Optional[float] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import mlx.core as mx
        from mlx_vlm import generate

        if self.model is None or self.processor is None or self.config_dict is None:
            raise RuntimeError("MLXVLMRunnerV18.call invoked before entering context.")

        n_img = 1 if image_path is not None else 0
        formatted = format_prompt_v18(
            self.processor,
            self.config_dict,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            num_images=n_img,
        )

        # Give Muse-Glimmer extra token budget for its low-strength visual inspection before JSON
        eff_max_tokens = int(max_tokens)
        if self.model_key == "muse_30b":
            eff_max_tokens = max(eff_max_tokens, 512 if (meta or {}).get("role") in ("receiver", "copy_reader", "orig_reader") else 768)

        gen_kwargs: Dict[str, Any] = {
            "max_tokens": eff_max_tokens,
            "temperature": float(temperature),
            "verbose": False,
        }
        if repetition_penalty is not None and repetition_penalty > 1.0:
            gen_kwargs["repetition_penalty"] = float(repetition_penalty)

        mx.random.seed(int(seed))
        t0 = time.perf_counter()
        try:
            res = generate(
                self.model,
                self.processor,
                formatted,
                image=[str(image_path)] if image_path is not None else None,
                **gen_kwargs,
            )
        except TypeError:
            # Graceful fallback if a specific model wrapper doesn't accept repetition_penalty
            gen_kwargs.pop("repetition_penalty", None)
            mx.random.seed(int(seed))
            res = generate(
                self.model,
                self.processor,
                formatted,
                image=[str(image_path)] if image_path is not None else None,
                **gen_kwargs,
            )
        elapsed = round(time.perf_counter() - t0, 4)
        peak_gib = round(float(mx.get_peak_memory()) / (1024.0 ** 3), 3)
        self.peak_memory_gib = max(self.peak_memory_gib, peak_gib)
        self.call_count += 1

        raw_text = str(getattr(res, "text", "") or "")
        clean_text = runner17.strip_thinking_blocks(raw_text)
        record = {
            "call_id": call_id,
            "model_key": self.model_key,
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "has_image": bool(image_path is not None),
            "image_path": str(image_path) if image_path is not None else None,
            "max_tokens": eff_max_tokens,
            "temperature": float(temperature),
            "seed": int(seed),
            "latency_sec": elapsed,
            "prompt_tokens": int(getattr(res, "prompt_tokens", 0) or 0),
            "generation_tokens": int(getattr(res, "generation_tokens", 0) or 0),
            "prompt_tps": round(float(getattr(res, "prompt_tps", 0.0) or 0.0), 2),
            "generation_tps": round(float(getattr(res, "generation_tps", 0.0) or 0.0), 2),
            "peak_memory_gib": peak_gib,
            "finish_reason": str(getattr(res, "finish_reason", "") or ""),
            "raw_text": raw_text,
            "clean_text": clean_text,
            "meta": meta or {},
        }
        with self.raw_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

        runner17._safe_clear_cache(mx)
        if peak_gib > self.max_peak_gib_guard:
            raise MemoryError(
                f"Runtime peak RAM guard exceeded on {self.model_key} call {call_id}: "
                f"{peak_gib:.2f} GiB > {self.max_peak_gib_guard:.2f} GiB"
            )
        return record
