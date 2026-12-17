#!/usr/bin/env python3
"""
Route 2 v17 Neutral Chinese Prompts, Strict JSON Parsers, and Archive Formatters.

Design & Anti-Leakage Guarantees (all Round-1 P0/P1/P2 fixes applied):
1. 100% neutral task language: ZERO historical/linguistic/cognitive leakage words
   (verified automatically by verify_prompt_neutrality).
2. Explicit neutral system prompt overrides Mistral 3.2's clarification-refusal default and
   requests compact single-line JSON (zero truncation waste).
3. Dynamic validated prompt example tokens (ex_tok asserted against dcs.validate_letter_string).
4. Exact PNG layout synchronization:
   - format_archive_for_prompt runs BEFORE msg_desc so receiver wording matches 1-row vs 2-band
     PNGs and explicitly states row-major grid ordering (4 cols/row) when >4 archive pictures exist.
   - Asserts len(rec.picture_imgs) == count(picture slots) to eliminate silent index desync.
5. Explicit 0..15 geometry rules in prompts: (0,0) top-left, 1.5<=r<=7.5 inside 0..15 for BOTH
   circle and arc, arc degrees clockwise with 15 <= (a1-a0)%360 <= 350, <=5 isolated dots & <=6 components.
6. Strict parser accounting separating schema_or_geom_fail vs anti_cheat_fail cleanly;
   parse failures and gate violations are ALWAYS kept in denominators.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent
_ENGINE_DIR = Path(__file__).resolve().parent
_V15_DIR = Path(__file__).resolve().parent
_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_ENGINE_DIR), str(_V15_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import anti_cheat_gates_base as gates  # noqa: E402
import clay_tablet_schema as cts  # noqa: E402
import dual_channel_schema as dcs  # noqa: E402
import mlx_vlm_runner as runner_mod  # noqa: E402


# ---------------- 1. Canonical <-> Neutral Chinese Label Maps ----------------

SYSTEM_PROMPT_NEUTRAL = (
    "你是一个双通道信号编码与解码实验的参与者。"
    "无论当前信息是否完整或存在歧义，你都必须直接输出唯一一个合法的单行紧凑 JSON 对象（不要缩进或换行），给出你的最佳方案或最佳判断。"
    "严禁反问、严禁拒绝作答、严禁在 JSON 之外输出任何解释性文本或推理过程。"
)

FORBIDDEN_LEAKAGE_WORDS: Tuple[str, ...] = (
    "文字", "泥版", "象形", "形声", "甲骨", "楔形", "历史", "语音",
    "意符", "声符", "表意", "表音", "古埃及", "苏美尔", "汉字演化", "巴别塔",
)

STANDARD_DIM0_ZH: Dict[str, str] = {
    "barley": "大麦",
    "sheep": "绵羊",
    "vessel": "陶罐",
    "ox": "耕牛",
}
EXPANDED_DIM0_ZH: Dict[str, str] = {
    "barley_raw": "原粮大麦",
    "barley_malt": "酿酒麦芽",
    "sheep_ram": "公羊",
    "sheep_ewe": "母羊",
    "vessel_oil": "油罐",
    "vessel_wine": "酒罐",
    "ox_plow": "犁田耕牛",
    "ox_beef": "肉用菜牛",
}
SWAPPED_DIM0_ZH: Dict[str, str] = {
    "guarantee": "担保",
    "arbitration": "仲裁",
    "accounting": "记账",
    "notice": "通告",
}
QTY_ZH: Dict[str, str] = {
    "one": "1份",
    "two": "2份",
    "five": "5份",
    "ten": "10份",
}
STANDARD_DIM2_ZH: Dict[str, str] = {
    "pay_now": "当场结清",
    "credit": "延期赊账",
    "gift": "仪式赠礼",
    "deposit": "代为寄存",
}
SWAPPED_DIM2_ZH: Dict[str, str] = {
    "cart": "牛车",
    "boat": "木船",
    "porter": "挑夫",
    "donkey": "毛驴",
}


def get_world_label_maps(
    world_type: Literal["standard_64", "expanded_128", "swapped_64", "mini_16", "mini_32"],
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str], Tuple[str, str, str]]:
    if world_type == "standard_64":
        return STANDARD_DIM0_ZH, QTY_ZH, STANDARD_DIM2_ZH, ("物品", "数量", "交割方式")
    if world_type == "expanded_128":
        return EXPANDED_DIM0_ZH, QTY_ZH, STANDARD_DIM2_ZH, ("细分物品", "数量", "交割方式")
    if world_type == "swapped_64":
        return SWAPPED_DIM0_ZH, QTY_ZH, SWAPPED_DIM2_ZH, ("服务类别", "数量", "运输方式")
    if world_type == "mini_16":
        d0 = {k: STANDARD_DIM0_ZH[k] for k in ("barley", "sheep")}
        d1 = {k: QTY_ZH[k] for k in ("one", "five")}
        return d0, d1, STANDARD_DIM2_ZH, ("物品", "数量", "交割方式")
    if world_type == "mini_32":
        d0 = {k: EXPANDED_DIM0_ZH[k] for k in ("barley_raw", "barley_malt", "sheep_ram", "sheep_ewe")}
        d1 = {k: QTY_ZH[k] for k in ("one", "five")}
        return d0, d1, STANDARD_DIM2_ZH, ("细分物品", "数量", "交割方式")
    raise ValueError(f"Unknown world_type: {world_type}")


def verify_prompt_neutrality(prompt_text: str) -> Tuple[bool, List[str]]:
    hits = [w for w in FORBIDDEN_LEAKAGE_WORDS if w in prompt_text]
    return (len(hits) == 0), hits


assert verify_prompt_neutrality(SYSTEM_PROMPT_NEUTRAL)[0], "SYSTEM_PROMPT_NEUTRAL violated neutrality!"


def pick_valid_example_tokens(alphabet: Sequence[str], n: int = 1, length: int = 2) -> List[str]:
    """Deterministically pick n distinct tokens of given length that ALL pass dcs.validate_letter_string."""
    out: List[str] = []
    seen = set()
    alpha = list(alphabet)
    # Enumerate pairs/triples deterministically
    for i in range(len(alpha)):
        for j in range(len(alpha)):
            if length == 2:
                cand = alpha[i] + alpha[j]
            else:
                cand = (alpha[i] + alpha[j] + alpha[(i + j) % len(alpha)])[:length]
            if cand in seen:
                continue
            ok, _ = dcs.validate_letter_string(cand, alphabet=alpha, max_len=4)
            if ok:
                seen.add(cand)
                out.append(cand)
                if len(out) >= n:
                    return out
    raise RuntimeError(f"Could not find {n} valid tokens of length {length} from alphabet {alpha}")


# ---------------- 2. Archive Record Representation (Zero Coordinates Exposed) ----------------

@dataclass
class ArchiveRecord:
    meaning_id: str
    dim0: str
    dim1: str
    dim2: str
    slot_kinds: Tuple[str, ...]
    string_slots: Tuple[str, ...]
    picture_imgs: Tuple[Image.Image, ...]
    payoff: float
    correct_dims: int
    zipf_tier: str = "mid"
    is_legacy_epoch: bool = False


def format_archive_for_prompt(
    archive: Sequence[ArchiveRecord],
    world_type: Literal["standard_64", "expanded_128", "swapped_64", "mini_16", "mini_32"],
    for_role: Literal["sender", "receiver"],
    has_incoming_pictures: bool = False,
) -> Tuple[str, List[Image.Image]]:
    """
    Build a concise archive text block (ZERO stroke coordinates!) plus the ordered list of
    rendered picture thumbnails to stitch into the single composite image.
    Wording strictly matches whether the PNG has 1 band or 2 bands and whether thumbnails wrap into rows.
    """
    if not archive:
        return "", []
    d0_map, d1_map, d2_map, _ = get_world_label_maps(world_type)
    lines: List[str] = []
    thumbs: List[Image.Image] = []
    pic_counter = 0
    two_band_receiver = (for_role == "receiver") and has_incoming_pictures

    for idx, rec in enumerate(archive, 1):
        n_pic_expected = sum(1 for k in rec.slot_kinds if k == "picture")
        assert len(rec.picture_imgs) == n_pic_expected, (
            f"ArchiveRecord {rec.meaning_id} picture count mismatch: {len(rec.picture_imgs)} vs {n_pic_expected}"
        )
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
        lines.append(f"- 示例{idx}: {m_str} -> " + " + ".join(slot_descs))

    grid_cols = runner_mod.ARCHIVE_GRID_COLS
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
        header = f"【本组已有成功通信示例{order_hint}；你可以沿用、精简或组合既有习惯】\n"
    else:
        header = f"【本组已有成功通信示例{order_hint}】\n"
    return header + "\n".join(lines) + "\n", thumbs


# ---------------- 3. Prompt Builders (Sender / Receiver / Copier / Copy-Reader) ----------------

_GEOMETRY_RULES_ZH = (
    "  * 坐标系：0..15 平面网格，(0,0) 在左上角，(15,15) 在右下角，每格最多 8 条基本笔画：\n"
    "  * line: [x0, y0, x1, y1]（坐标须在 0..15）\n"
    "  * circle: [cx, cy, r]（1.5 <= r <= 7.5，且圆周整体在 0..15 内）\n"
    "  * arc: [cx, cy, r, a0, a1]（1.5 <= r <= 7.5，a0/a1 为顺时针角度 0..360，跨度 15 <= (a1-a0)%360 <= 350，整段弧须在 0..15 内；整圆请用 circle，小点请用 dot）\n"
    "  * dot: [cx, cy]（坐标在 0..15；单格孤立圆点不超过 5 个，分离连通块不超过 6 个）\n"
    "  * 严禁在图画中绘制任何字母、阿拉伯数字、罗马数字、汉字或密集摩斯点阵；违规槽位将被清零。\n"
)


def build_sender_prompt(
    dim0: str,
    dim1: str,
    dim2: str,
    world_type: Literal["standard_64", "expanded_128", "swapped_64", "mini_16", "mini_32"],
    allowed_mode: Literal["picture_only", "string_only", "hybrid"],
    alphabet: Sequence[str],
    cost_weight: float = 0.05,
    kappa: float = 1.0,
    archive: Sequence[ArchiveRecord] = (),
) -> Tuple[str, List[Image.Image]]:
    d0_map, d1_map, d2_map, (t0, t1, t2) = get_world_label_maps(world_type)
    opts0 = " / ".join(d0_map.values())
    opts1 = " / ".join(d1_map.values())
    opts2 = " / ".join(d2_map.values())
    alpha_str = ", ".join(alphabet)
    ex_tok = pick_valid_example_tokens(alphabet, n=1, length=2)[0]
    ok_ex, reason_ex = dcs.validate_letter_string(ex_tok, alphabet=alphabet, max_len=4)
    assert ok_ex, f"Example token {ex_tok} failed validation: {reason_ex}"

    if allowed_mode == "picture_only":
        channel_rules = (
            "可用信号通道：仅允许使用【图画格】(kind=\"picture\")，共 1 至 3 个有序槽位。\n"
            + _GEOMETRY_RULES_ZH
            + "- 成本：每条笔画成本 = 1 + 0.15 × 归一化长度。"
        )
        json_example = (
            '{"slots":[{"kind":"picture","primitives":['
            '{"kind":"circle","params":[8,8,4]},'
            '{"kind":"line","params":[4,8,12,8]}]}]}'
        )
    elif allowed_mode == "string_only":
        channel_rules = (
            "可用信号通道：仅允许使用【短字母串格】(kind=\"string\")，共 1 至 3 个有序槽位。\n"
            f"- 每个字母串仅可由以下 6 个小写无义辅音组成：[{alpha_str}]，长度 1 至 4 个字母。\n"
            "- 严禁使用数字、真实英文单词、常见缩写、罗马数字或拼音；违规槽位将被清零。\n"
            f"- 成本：每个字母成本 = {kappa:.2f}。"
        )
        json_example = f'{{"slots":[{{"kind":"string","text":"{ex_tok}"}}]}}'
    else:
        channel_rules = (
            "可用信号通道：可自由组合【图画格】(kind=\"picture\") 与【短字母串格】(kind=\"string\")，总计 1 至 3 个有序槽位。\n"
            "- 图画格：\n"
            + _GEOMETRY_RULES_ZH
            + f"- 字母串格：仅可用以下 6 个小写辅音 [{alpha_str}]，长度 1..4，严禁数字、真实单词、缩写、罗马数字或拼音。\n"
            f"- 成本：图画格每条笔画约 1 + 0.15×归一化长度；字母串格每个字母成本 = {kappa:.2f}。"
        )
        json_example = (
            '{"slots":['
            '{"kind":"picture","primitives":[{"kind":"circle","params":[8,8,4]}]},'
            f'{{"kind":"string","text":"{ex_tok}"}}'
            ']}'
        )

    arch_text, arch_thumbs = format_archive_for_prompt(
        archive, world_type=world_type, for_role="sender", has_incoming_pictures=False
    )
    prompt = (
        "【任务：发送方编码】\n"
        "你需要向接收方发送一条简洁清晰的信号，让对方准确猜出目标状态的全部 3 个维度。\n"
        f"可选全集：{t0}=[{opts0}]；{t1}=[{opts1}]；{t2}=[{opts2}]。\n"
        f"目标状态：{t0}={d0_map[dim0]}，{t1}={d1_map[dim1]}，{t2}={d2_map[dim2]}。\n"
        f"收益公式：每猜对 1 个维度得 +1.0 分（满分 3.0），同时扣除 {cost_weight:.2f} × 总符号成本。\n"
        f"{channel_rules}\n"
        f"{arch_text}"
        "请只输出严格合法的单行紧凑 JSON，格式示例：\n"
        f"{json_example}"
    )
    ok, hits = verify_prompt_neutrality(prompt)
    assert ok, f"Prompt neutrality violated: {hits}"
    return prompt, arch_thumbs


def build_receiver_prompt(
    slot_kinds: Sequence[str],
    string_slots: Sequence[str],
    world_type: Literal["standard_64", "expanded_128", "swapped_64", "mini_16", "mini_32"],
    archive: Sequence[ArchiveRecord] = (),
    has_incoming_pictures: bool = False,
) -> Tuple[str, List[Image.Image]]:
    d0_map, d1_map, d2_map, (t0, t1, t2) = get_world_label_maps(world_type)
    opts0 = " / ".join(d0_map.values())
    opts1 = " / ".join(d1_map.values())
    opts2 = " / ".join(d2_map.values())

    # Compute archive text & thumbnails FIRST so msg_desc & img_note strictly match actual PNG bands!
    arch_text, arch_thumbs = format_archive_for_prompt(
        archive, world_type=world_type, for_role="receiver", has_incoming_pictures=has_incoming_pictures
    )
    two_band = has_incoming_pictures and len(arch_thumbs) > 0

    if not slot_kinds:
        msg_desc = "（本次信号为空或全部槽位无效，请根据封闭选项给出最佳猜测。）"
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

    first_d0 = next(iter(d0_map.values()))
    first_d1 = next(iter(d1_map.values()))
    first_d2 = next(iter(d2_map.values()))
    prompt = (
        "【任务：接收方解码】\n"
        "请根据收到的信号（以及下方可能给出的既有示例），从封闭选项中准确判断 3 个维度的值。\n"
        f"{img_note}"
        f"收到的有序信号：{msg_desc}\n"
        f"{arch_text}"
        "封闭选项（每个维度必须严格从以下中文标签中恰好选 1 个）：\n"
        f"- dim0 ({t0}): [{opts0}]\n"
        f"- dim1 ({t1}): [{opts1}]\n"
        f"- dim2 ({t2}): [{opts2}]\n"
        "无论是否确定，都必须直接输出唯一合法的单行紧凑 JSON，格式示例：\n"
        f'{{"dim0":"{first_d0}","dim1":"{first_d1}","dim2":"{first_d2}"}}'
    )
    ok, hits = verify_prompt_neutrality(prompt)
    assert ok, f"Prompt neutrality violated: {hits}"
    return prompt, arch_thumbs


def build_visual_copier_prompt() -> str:
    prompt = (
        "【任务：图形临摹】\n"
        "请仔细观察附图中的黑白几何图形，用 0..15 平面网格上的基本笔画将其尽量准确地重画出来（最多 8 条笔画）。\n"
        + _GEOMETRY_RULES_ZH
        + "请只输出严格合法的单行紧凑 JSON：\n"
        '{"primitives":[{"kind":"circle","params":[8,8,4]},{"kind":"line","params":[4,8,12,8]}]}'
    )
    ok, hits = verify_prompt_neutrality(prompt)
    assert ok, f"Prompt neutrality violated: {hits}"
    return prompt


def build_single_dim0_reader_prompt() -> str:
    opts0 = " / ".join(STANDARD_DIM0_ZH.values())
    prompt = (
        "【任务：单图识别】\n"
        "请观察附图中的黑白简图，从以下 4 个物品选项中选出最匹配的一项：\n"
        f"- dim0 (物品): [{opts0}]\n"
        "请直接输出严格合法的单行紧凑 JSON，格式示例：\n"
        '{"dim0":"大麦"}'
    )
    ok, hits = verify_prompt_neutrality(prompt)
    assert ok, f"Prompt neutrality violated: {hits}"
    return prompt


# ---------------- 4. Strict Deterministic JSON Extractors & Validators ----------------

def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not isinstance(text, str) or not text.strip():
        return None
    s = text.strip()
    # Non-greedy fenced JSON block scan first
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL | re.IGNORECASE):
        cand = m.group(1).strip()
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue

    # Balanced-brace scan from each '{'
    starts = [m.start() for m in re.finditer(r"\{", s)]
    for st in starts:
        depth = 0
        in_str = False
        esc = False
        for i in range(st, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        cand = s[st : i + 1]
                        try:
                            obj = json.loads(cand)
                            if isinstance(obj, dict):
                                return obj
                        except Exception:
                            break
    return None


def _parse_primitives_list(raw_prims: Any, max_primitives: int = 8) -> Tuple[Optional[cts.TabletSpec], str]:
    if not isinstance(raw_prims, list) or len(raw_prims) == 0:
        return None, "empty_or_invalid_primitives"
    if len(raw_prims) > max_primitives:
        return None, f"too_many_primitives:{len(raw_prims)}>{max_primitives}"
    prims: List[cts.Primitive] = []
    for p in raw_prims:
        if not isinstance(p, dict):
            return None, "primitive_not_dict"
        kind = str(p.get("kind", "")).strip().lower()
        params = p.get("params")
        if not isinstance(params, list):
            return None, "params_not_list"
        try:
            fparams = tuple(float(v) for v in params)
        except Exception:
            return None, "params_non_numeric"
        if any(not (v == v and abs(v) < 1e6) for v in fparams):
            return None, "params_nan_or_inf"
        prims.append(cts.Primitive(kind=kind, params=fparams))  # type: ignore[arg-type]
    spec = cts.TabletSpec("single", (cts.Component(tuple(prims), label="slot"),))
    try:
        spec.validate(max_primitives_per_component=max_primitives)
    except Exception as exc:
        return None, f"geometry_invalid:{exc}"
    return spec, "ok"


@dataclass
class ParsedSenderMessage:
    parse_ok: bool
    gate_violation: bool
    schema_or_geom_fail: bool
    anti_cheat_fail: bool
    violation_reasons: List[str]
    hybrid_msg: dcs.HybridMessage
    rendered_pictures: List[Image.Image]
    message_cost: float
    picture_stroke_cost: float
    string_char_len: int
    n_picture_slots: int
    n_string_slots: int
    slot_kinds: Tuple[str, ...]
    string_slots: Tuple[str, ...]


def parse_sender_output(
    clean_text: str,
    allowed_mode: Literal["picture_only", "string_only", "hybrid"],
    alphabet: Sequence[str],
    kappa: float = 1.0,
    max_slots: int = 3,
    max_primitives: int = 8,
    run_visual_gate: bool = True,
    jitter_seed: Optional[int] = None,
) -> ParsedSenderMessage:
    obj = extract_json_object(clean_text)
    if obj is None or not isinstance(obj.get("slots"), list) or len(obj["slots"]) == 0:
        return ParsedSenderMessage(
            parse_ok=False,
            gate_violation=False,
            schema_or_geom_fail=True,
            anti_cheat_fail=False,
            violation_reasons=["json_parse_or_slots_missing"],
            hybrid_msg=dcs.HybridMessage(slots=()),
            rendered_pictures=[],
            message_cost=0.0,
            picture_stroke_cost=0.0,
            string_char_len=0,
            n_picture_slots=0,
            n_string_slots=0,
            slot_kinds=(),
            string_slots=(),
        )

    raw_slots = obj["slots"]
    violation_reasons: List[str] = []
    gate_violation = False
    schema_or_geom_fail = False
    anti_cheat_fail = False
    if len(raw_slots) > max_slots:
        gate_violation = True
        schema_or_geom_fail = True
        violation_reasons.append(f"truncated_excess_slots:{len(raw_slots)}>{max_slots}")
        raw_slots = raw_slots[:max_slots]

    valid_slots: List[dcs.MessageSlot] = []
    rendered_imgs: List[Image.Image] = []
    pic_cost_sum = 0.0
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
            violation_reasons.append(f"slot_{idx}:mode_violation_string_in_picture_only")
            continue
        if allowed_mode == "string_only" and kind != "string":
            gate_violation = True
            anti_cheat_fail = True
            violation_reasons.append(f"slot_{idx}:mode_violation_picture_in_string_only")
            continue

        if kind == "picture":
            spec, geom_reason = _parse_primitives_list(sl.get("primitives"), max_primitives=max_primitives)
            if spec is None:
                gate_violation = True
                schema_or_geom_fail = True
                violation_reasons.append(f"slot_{idx}:{geom_reason}")
                continue
            img_clean = cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)
            if run_visual_gate:
                vg = gates.check_visual_anti_text(img_clean)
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
            sc = cts.stroke_cost(spec)
            pic_cost_sum += float(sc["stroke_cost"])
            valid_slots.append(dcs.MessageSlot(kind="picture", tablet=spec))
            rendered_imgs.append(img_final)
        else:
            raw_txt = sl.get("text")
            if not isinstance(raw_txt, str):
                gate_violation = True
                schema_or_geom_fail = True
                violation_reasons.append(f"slot_{idx}:string_not_str")
                continue
            sg = gates.check_string_anti_cheat(raw_txt, alphabet=alphabet, max_len=4)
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
    return ParsedSenderMessage(
        parse_ok=True,
        gate_violation=gate_violation,
        schema_or_geom_fail=schema_or_geom_fail,
        anti_cheat_fail=anti_cheat_fail,
        violation_reasons=violation_reasons,
        hybrid_msg=hmsg,
        rendered_pictures=rendered_imgs,
        message_cost=total_cost,
        picture_stroke_cost=round(pic_cost_sum, 4),
        string_char_len=str_len_sum,
        n_picture_slots=sum(1 for k in slot_kinds if k == "picture"),
        n_string_slots=sum(1 for k in slot_kinds if k == "string"),
        slot_kinds=slot_kinds,
        string_slots=string_slots,
    )


def _normalize_choice(val: Any, label_map: Dict[str, str]) -> Optional[str]:
    if not isinstance(val, str):
        return None
    v = val.strip()
    if v in label_map:
        return v
    v_low = v.lower()
    if v_low in label_map:
        return v_low
    rev = {zh: eng for eng, zh in label_map.items()}
    if v in rev:
        return rev[v]
    return None


def parse_receiver_output(
    clean_text: str,
    world_type: Literal["standard_64", "expanded_128", "swapped_64", "mini_16", "mini_32"],
) -> Dict[str, Any]:
    d0_map, d1_map, d2_map, _ = get_world_label_maps(world_type)
    obj = extract_json_object(clean_text)
    if obj is None:
        return {"parse_ok": False, "dim0": None, "dim1": None, "dim2": None, "reason": "json_parse_fail"}

    p0 = _normalize_choice(obj.get("dim0"), d0_map)
    p1 = _normalize_choice(obj.get("dim1"), d1_map)
    p2 = _normalize_choice(obj.get("dim2"), d2_map)
    parse_ok = (p0 is not None) and (p1 is not None) and (p2 is not None)
    reason = "ok" if parse_ok else f"invalid_dim_values:({obj.get('dim0')},{obj.get('dim1')},{obj.get('dim2')})"
    return {"parse_ok": parse_ok, "dim0": p0, "dim1": p1, "dim2": p2, "reason": reason}


def parse_copier_output(clean_text: str, max_primitives: int = 8) -> Tuple[bool, Optional[cts.TabletSpec], Optional[Image.Image], str]:
    obj = extract_json_object(clean_text)
    if obj is None:
        return False, None, None, "json_parse_fail"
    raw_prims = obj.get("primitives")
    if raw_prims is None and isinstance(obj.get("slots"), list) and obj["slots"]:
        first = obj["slots"][0]
        if isinstance(first, dict):
            raw_prims = first.get("primitives")
    spec, reason = _parse_primitives_list(raw_prims, max_primitives=max_primitives)
    if spec is None:
        return False, None, None, reason
    img = cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)
    vg = gates.check_visual_anti_text(img)
    if not vg["passed"]:
        return False, spec, img, f"visual_gate:{vg['reason']}"
    return True, spec, img, "ok"


def parse_single_dim0_output(clean_text: str) -> Dict[str, Any]:
    obj = extract_json_object(clean_text)
    if obj is None:
        return {"parse_ok": False, "dim0": None, "reason": "json_parse_fail"}
    p0 = _normalize_choice(obj.get("dim0"), STANDARD_DIM0_ZH)
    return {"parse_ok": p0 is not None, "dim0": p0, "reason": "ok" if p0 else f"invalid_dim0:{obj.get('dim0')}"}
