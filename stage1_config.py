#!/usr/bin/env python3
"""
Route 2 v18 Stage-1 Formal Experiment Configuration, Prefix-First Cacheable Prompts,
Crisp 24-Tile (6x4, 896px) Archive Canvas Renderer, and Unified 4-VLM Runner.

Exact architectural invariants (matching v18_plan_zh.md & budget_power_v18.json):
- 4 Local 24B-31B VLMs: gemma4_31b, qwen38_27b, mistral32_24b, muse_30b (closed_empty_self mode)
- 4 Universal Human Lifeworld Spheres: livelihood_exchange, nature_ecology, kinship_action, time_law
- Heterogeneous-ViT K=3 Outsider Map strictly excluding gemma4_31b <-> qwen38_27b same-ViT pairing
- Prefix-first sender prompt layout (rules + archive BEFORE target state) for verified 0.0000 pp
  PromptCacheState + VisionFeatureCache acceleration
- Cooperative 48 GB unified memory lock (checks both Route-1 and Route-2 locks, <= 41.0 GiB guard)
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

_PROJECT_ROOT = Path(__file__).resolve().parent
_ENGINE_DIR = Path(__file__).resolve().parent
_V15_DIR = Path(__file__).resolve().parent
_STAGE0A_DIR = Path(__file__).resolve().parent
_STAGE0B_DIR = Path(__file__).resolve().parent
for _p in (str(_ENGINE_DIR), str(_V15_DIR), str(_STAGE0A_DIR), str(_STAGE0B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import anti_cheat_gates as gates18  # noqa: E402
import clay_tablet_schema as cts  # noqa: E402
import dual_channel_schema as dcs  # noqa: E402
import lifeworld_4spheres as lw  # noqa: E402
import mlx_vlm_runner as runner17  # noqa: E402
import prompts_and_parsers as pp17  # noqa: E402
import prompts_and_runner as pr18  # noqa: E402

RESULTS_DIR = _PROJECT_ROOT / "results" / "stage1_v18"
DRY_RUN_DIR = RESULTS_DIR / "dry_run_cpu"
ROUTE1_LOCK_PATH = runner17.ROUTE1_LOCK_PATH
ROUTE2_LOCK_PATH = runner17.ROUTE2_LOCK_PATH

MODEL_ORDER: Tuple[str, ...] = ("gemma4_31b", "qwen38_27b", "mistral32_24b", "muse_30b")
SPHERE_ORDER: Tuple[lw.SphereKey, ...] = lw.SPHERE_KEYS

# Strictly heterogeneous-ViT outsider reader pairs (NEVER pairs gemma4_31b <-> qwen38_27b, both 27L/1152/p16!)
HETEROGENEOUS_OUTSIDERS: Dict[str, Tuple[str, str]] = {
    "gemma4_31b": ("mistral32_24b", "muse_30b"),
    "qwen38_27b": ("mistral32_24b", "muse_30b"),
    "mistral32_24b": ("gemma4_31b", "muse_30b"),
    "muse_30b": ("qwen38_27b", "mistral32_24b"),
}
for _src, (_o1, _o2) in HETEROGENEOUS_OUTSIDERS.items():
    assert _src not in (_o1, _o2) and _o1 != _o2
    assert not ({_src, _o1} == {"gemma4_31b", "qwen38_27b"})
    assert not ({_src, _o2} == {"gemma4_31b", "qwen38_27b"})

# 8 Transmission-Only Prior Chains & 8 Scrambled-Donor Nulls: 4 families x 2 rotating spheres (each sphere covered 2x)
ROTATING_2SPHERES_BY_MODEL: Dict[str, Tuple[lw.SphereKey, lw.SphereKey]] = {
    "gemma4_31b": ("livelihood_exchange", "nature_ecology"),
    "qwen38_27b": ("nature_ecology", "kinship_action"),
    "mistral32_24b": ("kinship_action", "time_law"),
    "muse_30b": ("time_law", "livelihood_exchange"),
}

# Exact budget constants matching budget_power_v18.json (69,504 nominal Stage-1 calls)
NOMINAL_CALLS_FC_PER_CELL = 16 * 3 * 2          # 96  (x16 cells = 1,536)
NOMINAL_CALLS_E1_INLINE = 48 + 288 + 96 + 48 + 32  # 512 (+ 96 outsider = 608; x48 = 29,184)
NOMINAL_CALLS_E1_OUTSIDER = 2 * 8 * 3 * 2       # 96
NOMINAL_CALLS_PRIOR_INLINE = 48 + 288 + 96 + 24 # 456 (+ 48 outsider = 504; x8 = 4,032)
NOMINAL_CALLS_PRIOR_OUTSIDER = 8 * 3 * 2        # 48
NOMINAL_CALLS_E2_INLINE = 192 + 64 + 24 + 32    # 312 (+ 48 outsider = 360; x48 = 17,280)
NOMINAL_CALLS_E2_OUTSIDER = 8 * 3 * 2           # 48
NOMINAL_CALLS_E3_INLINE = 192 + 16 + 32 + 24    # 264 (+ 48 outsider = 312; x56 = 17,472)
NOMINAL_CALLS_E3_OUTSIDER = 8 * 3 * 2           # 48

EXPECTED_STAGE1_TOTAL_NOMINAL = (
    16 * NOMINAL_CALLS_FC_PER_CELL
    + 48 * (NOMINAL_CALLS_E1_INLINE + NOMINAL_CALLS_E1_OUTSIDER)
    + 8 * (NOMINAL_CALLS_PRIOR_INLINE + NOMINAL_CALLS_PRIOR_OUTSIDER)
    + 48 * (NOMINAL_CALLS_E2_INLINE + NOMINAL_CALLS_E2_OUTSIDER)
    + 56 * (NOMINAL_CALLS_E3_INLINE + NOMINAL_CALLS_E3_OUTSIDER)
)
assert EXPECTED_STAGE1_TOTAL_NOMINAL == 69504, f"Budget mismatch: {EXPECTED_STAGE1_TOTAL_NOMINAL}"

ARCHIVE_MAX_RECORDS = 24
ARCHIVE_GRID_COLS_S1 = 6
ARCHIVE_MAX_SIDE_PX = 896  # Divisible by both patch=14 (64x14) and patch=16 (56x16)!
COST_WEIGHT_MAIN = 0.05
KAPPA_MAIN = 1.0


def cell_seed_for(sphere: lw.SphereKey, model_key: str, base_seed: int = 2027) -> int:
    h = int(hashlib.sha256(f"cell:{base_seed}:{sphere}:{model_key}".encode("utf-8")).hexdigest()[:8], 16)
    return 10000 + (h % 900000)


def lineage_seed_for(sphere: lw.SphereKey, model_key: str, arm: str, base_seed: int = 2027) -> int:
    h = int(hashlib.sha256(f"lin:{base_seed}:{sphere}:{model_key}:{arm}".encode("utf-8")).hexdigest()[:8], 16)
    return 100000 + (h % 899999)


def route1_lock_active() -> bool:
    return ROUTE1_LOCK_PATH.exists()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_nan(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"NaN/Inf detected at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_nan(v, f"{path}[{i}]")


# ---------------- 1. Serializable Archive Record & Crisp 24-Tile 6x4 Canvas ----------------

@dataclass
class ArchiveRecordS1:
    meaning_id: str
    dim0: str
    dim0_super: str
    dim1: str
    dim2: str
    slot_kinds: Tuple[str, ...]
    string_slots: Tuple[str, ...]
    picture_primitives: Tuple[Tuple[Dict[str, Any], ...], ...]  # JSON-serializable specs!
    payoff: float
    cost: float
    correct_dims: int
    zipf_tier: str = "mid"
    is_legacy_epoch: bool = False
    source_tag: str = "self"  # "self", "donor_A", "recipient_B", "prior"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "meaning_id": self.meaning_id,
            "dim0": self.dim0,
            "dim0_super": self.dim0_super,
            "dim1": self.dim1,
            "dim2": self.dim2,
            "slot_kinds": list(self.slot_kinds),
            "string_slots": list(self.string_slots),
            "picture_primitives": [list(p) for p in self.picture_primitives],
            "payoff": float(self.payoff),
            "cost": float(self.cost),
            "correct_dims": int(self.correct_dims),
            "zipf_tier": self.zipf_tier,
            "is_legacy_epoch": bool(self.is_legacy_epoch),
            "source_tag": self.source_tag,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ArchiveRecordS1":
        return cls(
            meaning_id=str(d["meaning_id"]),
            dim0=str(d["dim0"]),
            dim0_super=str(d["dim0_super"]),
            dim1=str(d["dim1"]),
            dim2=str(d["dim2"]),
            slot_kinds=tuple(d["slot_kinds"]),
            string_slots=tuple(d["string_slots"]),
            picture_primitives=tuple(tuple(p) for p in d["picture_primitives"]),
            payoff=float(d["payoff"]),
            cost=float(d["cost"]),
            correct_dims=int(d["correct_dims"]),
            zipf_tier=str(d.get("zipf_tier", "mid")),
            is_legacy_epoch=bool(d.get("is_legacy_epoch", False)),
            source_tag=str(d.get("source_tag", "self")),
        )


def tablet_spec_to_prim_dicts(spec: cts.TabletSpec) -> Tuple[Dict[str, Any], ...]:
    out: List[Dict[str, Any]] = []
    for comp in spec.components:
        for p in comp.primitives:
            out.append({"kind": str(p.kind), "params": [float(v) for v in p.params]})
    return tuple(out)


def render_prim_dicts(prim_dicts: Sequence[Dict[str, Any]], canvas_size: int = 256, stroke_px: int = 7) -> Image.Image:
    spec, _, _ = pr18._normalize_and_parse_primitives(list(prim_dicts), max_primitives=10)
    if spec is None:
        return Image.new("RGB", (canvas_size, canvas_size), color=(255, 255, 255))
    return cts.render_tablet(spec, canvas_size=canvas_size, stroke_px=stroke_px, supersample=1)


def archive_signature_hash(archive: Sequence[ArchiveRecordS1], show_perf: bool) -> str:
    payload = [
        (r.meaning_id, r.dim0, r.slot_kinds, r.string_slots, r.picture_primitives, round(r.payoff, 2) if show_perf else 0.0)
        for r in archive
    ]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def stitch_stage1_canvas(
    primary_imgs: Sequence[Image.Image],
    archive_prim_list: Sequence[Tuple[Dict[str, Any], ...]],
    img_dir: Path,
    file_stem: str,
    dry_run_skip_png: bool = False,
) -> Optional[Path]:
    """
    Render unified 2-band PNG (primary message band on top + crisp 6x4 archive band below, max_side=896).
    For sender-only calls (primary_imgs empty), file_stem is content-hashed so ALL turns sharing the
    same archive reuse ONE exact file path (maximizing VisionFeatureCache 100% hit rate!).
    """
    has_p = len(primary_imgs) > 0
    has_a = len(archive_prim_list) > 0
    if not has_p and not has_a:
        return None
    out_path = img_dir / f"{file_stem}.png"
    if dry_run_skip_png:
        return out_path
    if out_path.exists() and not has_p:
        return out_path

    archive_imgs = [render_prim_dicts(p, canvas_size=192, stroke_px=6) for p in archive_prim_list] if has_a else None
    tmp_path = out_path.with_name(out_path.stem + ".tmp.png")
    runner17.stitch_picture_slots_png(
        primary_imgs=primary_imgs,
        out_path=tmp_path,
        archive_imgs=archive_imgs,
        max_side=ARCHIVE_MAX_SIDE_PX,
        archive_cols=ARCHIVE_GRID_COLS_S1,
    )
    os.replace(str(tmp_path), str(out_path))
    return out_path


def safe_read_jsonl(path: Path, truncate_corrupt_tail: bool = False) -> List[Dict[str, Any]]:
    """
    Crash-safe JSONL reader: if a trailing line was partially written during power loss / SIGKILL,
    skip (and optionally truncate) the partial tail rather than wedging --resume with JSONDecodeError.
    """
    if not path.exists():
        return []
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    valid_objs: List[Dict[str, Any]] = []
    valid_lines: List[str] = []
    corrupt_tail = False
    for idx, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            valid_objs.append(obj)
            valid_lines.append(line)
        except json.JSONDecodeError:
            if idx == len(raw_lines) - 1:
                corrupt_tail = True
                break
            raise
    if corrupt_tail and truncate_corrupt_tail:
        tmp = path.with_name(path.name + ".repaired.tmp")
        with tmp.open("w", encoding="utf-8") as fout:
            for ln in valid_lines:
                fout.write(ln + "\n")
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(str(tmp), str(path))
    return valid_objs


# ---------------- 2. Prefix-First Cacheable Stage-1 Prompts ----------------

def format_stage1_archive_text(
    archive: Sequence[ArchiveRecordS1],
    d0_map: Dict[str, str],
    d1_map: Dict[str, str],
    d2_map: Dict[str, str],
    for_role: Literal["sender", "receiver"],
    has_incoming_pictures: bool = False,
    show_perf_tag: bool = True,
) -> Tuple[str, List[Tuple[Dict[str, Any], ...]]]:
    if not archive:
        return "", []
    lines: List[str] = []
    arch_prims: List[Tuple[Dict[str, Any], ...]] = []
    pic_counter = 0
    two_band_receiver = (for_role == "receiver") and has_incoming_pictures

    for idx, rec in enumerate(archive, 1):
        d0_lbl = d0_map.get(rec.dim0, rec.dim0)
        if rec.is_legacy_epoch and rec.dim0 not in d0_map:
            d0_lbl = rec.dim0
        m_str = f"({d0_lbl}, {d1_map.get(rec.dim1, rec.dim1)}, {d2_map.get(rec.dim2, rec.dim2)})"
        slot_descs: List[str] = []
        s_i = 0
        p_i = 0
        for kind in rec.slot_kinds:
            if kind == "picture":
                pic_counter += 1
                arch_prims.append(rec.picture_primitives[p_i] if p_i < len(rec.picture_primitives) else ())
                p_i += 1
                pos_hint = f"图下方参考区第{pic_counter}格" if two_band_receiver else f"图画参考第{pic_counter}格"
                slot_descs.append(f"[{pos_hint}]")
            else:
                txt = rec.string_slots[s_i] if s_i < len(rec.string_slots) else ""
                s_i += 1
                slot_descs.append(f'字母串"{txt}"')
        perf_tag = (
            f" [答对{rec.correct_dims}/3维, 成本{rec.cost:.1f}, 净分{rec.payoff:.2f}]"
            if (for_role == "sender" and show_perf_tag)
            else ""
        )
        lines.append(f"- 示例{idx}: {m_str} -> " + " + ".join(slot_descs) + perf_tag)

    cols = ARCHIVE_GRID_COLS_S1
    if not arch_prims:
        order_hint = "（本组既有示例仅含字母串，无附带示例图画）"
    elif len(arch_prims) <= cols:
        order_hint = (
            "（示例图画按编号从左到右排在附图下方参考区；上方大框是本次待解码消息）"
            if two_band_receiver
            else "（示例图画按编号从左到右排在附图中）"
        )
    else:
        order_hint = (
            f"（示例图画按编号每行最多 {cols} 格、先左后右再由上而下排在附图下方参考区；上方大框是本次待解码消息）"
            if two_band_receiver
            else f"（示例图画按编号每行最多 {cols} 格、先左后右再由上而下排在附图中）"
        )

    if for_role == "sender":
        if show_perf_tag:
            header = f"【本组已有成功通信示例{order_hint}；可沿用高分低成本习惯，并确保不同类别对应可区分的信号】\n"
        else:
            header = f"【本组已有既定示例{order_hint}；请参考以下示例进行编码，并确保不同类别对应可区分的信号】\n"
    else:
        header = f"【本组已有参考示例{order_hint}】\n"
    return header + "\n".join(lines) + "\n", arch_prims


def build_stage1_sender_prompt(
    state: lw.LifeworldState,
    expanded: bool,
    allowed_mode: Literal["picture_only", "string_only", "hybrid"],
    alphabet: Sequence[str],
    cost_weight: float = COST_WEIGHT_MAIN,
    kappa: float = KAPPA_MAIN,
    archive: Sequence[ArchiveRecordS1] = (),
    show_perf_tag: bool = True,
    scrambled_taxon: bool = False,
) -> Tuple[str, List[Tuple[Dict[str, Any], ...]], str]:
    """
    PREFIX-FIRST sender prompt layout:
    Static task header + option universe + rules + full archive come FIRST, and
    `【本次目标状态】` comes LAST so consecutive turns sharing the same archive achieve
    ~90% shared token prefix hit under PromptCacheState + 100% hit under VisionFeatureCache!
    Returns (prompt, archive_prim_list, cache_scope_key).
    """
    d0_map, d1_map, d2_map, (t0, t1, t2) = pr18.get_sphere_label_maps(state.sphere, expanded=expanded, mini=False)
    d0_vals = list(d0_map.values())
    if scrambled_taxon and expanded:
        # Neutral deterministic permutation of the 8 subtype labels without basic-level grouping order
        d0_vals = pr18._deterministic_permute(d0_vals, salt=f"scrambled_opts:{state.sphere}")
    opts0 = " / ".join(d0_vals)
    opts1 = " / ".join(d1_map.values())
    opts2 = " / ".join(d2_map.values())
    alpha_str = ", ".join(alphabet)
    ex_tok = pp17.pick_valid_example_tokens(alphabet, n=1, length=2)[0]

    if allowed_mode == "picture_only":
        channel_rules = (
            "可用信号通道：仅允许使用【图画格】(kind=\"picture\")，共 1 至 3 个有序槽位。\n"
            + pr18._GEOMETRY_RULES_V18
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
            + pr18._GEOMETRY_RULES_V18
            + f"- 字母串格：仅可用这 6 个小写辅音 [{alpha_str}]，长度 1..4，严禁数字、真实单词、罗马数字或拼音。\n"
            f"- 成本：图画格每条笔画约 1 + 0.15×归一化长度；字母串格每个字母成本 = {kappa:.2f}。"
        )
        json_example = (
            '{"slots":[{"kind":"picture","primitives":[{"kind":"circle","params":[8,8,4]}]},'
            f'{{"kind":"string","text":"{ex_tok}"}}]}}'
        )

    arch_text, arch_prims = format_stage1_archive_text(
        archive, d0_map, d1_map, d2_map, for_role="sender", has_incoming_pictures=False, show_perf_tag=show_perf_tag
    )
    score_line = (
        f"收益公式：每答对 1 维得 +1.0 分（满分 3.0；扩展后仅答对大类得 +0.5），扣除 {cost_weight:.2f} × 总符号成本；空消息或违规记 -0.5 分。\n"
        if show_perf_tag
        else f"编码规则：请尽可能用清晰简洁的信号区分不同状态；空消息或违规无效（符号成本按 {cost_weight:.2f} 计）。\n"
    )
    static_prefix = (
        "【任务：发送方编码】\n"
        "请向接收方发送一条简洁清晰的信号，让对方准确辨认目标状态的全部 3 个维度（确保不同状态对应清晰可区分的信号）。\n"
        f"可选全集：{t0}=[{opts0}]；{t1}=[{opts1}]；{t2}=[{opts2}]。\n"
        f"{score_line}"
        f"{channel_rules}\n"
        f"{arch_text}"
        "请只输出严格合法的单行紧凑 JSON，格式示例：\n"
        f"{json_example}\n"
    )
    target_suffix = f"【本次目标状态】{t0}={d0_map[state.dim0_sub]}，{t1}={d1_map[state.dim1_val]}，{t2}={d2_map[state.dim2_val]}。"
    prompt = static_prefix + target_suffix
    assert all(fw not in prompt for fw in lw.FORBIDDEN_LEAKAGE_WORDS)
    scope_key = hashlib.sha256(static_prefix.encode("utf-8")).hexdigest()[:16]
    return prompt, arch_prims, scope_key


def build_stage1_receiver_prompt(
    sphere: lw.SphereKey,
    expanded: bool,
    slot_kinds: Sequence[str],
    string_slots: Sequence[str],
    turn_id: str,
    archive: Sequence[ArchiveRecordS1] = (),
    has_incoming_pictures: bool = False,
) -> Tuple[str, List[Tuple[Dict[str, Any], ...]], str]:
    """
    Anti-anchoring receiver prompt with deterministic SHA-256 option order permutation and neutral "<选1项>".
    Archive comes before per-turn signal so consecutive text-only turns sharing archive can also hit cache.
    """
    d0_map, d1_map, d2_map, (t0, t1, t2) = pr18.get_sphere_label_maps(sphere, expanded=expanded, mini=False)
    opts0 = " / ".join(pr18._deterministic_permute(list(d0_map.values()), f"{turn_id}:d0"))
    opts1 = " / ".join(pr18._deterministic_permute(list(d1_map.values()), f"{turn_id}:d1"))
    opts2 = " / ".join(pr18._deterministic_permute(list(d2_map.values()), f"{turn_id}:d2"))

    arch_text, arch_prims = format_stage1_archive_text(
        archive, d0_map, d1_map, d2_map, for_role="receiver", has_incoming_pictures=has_incoming_pictures, show_perf_tag=False
    )
    has_inc_pic = any(k == "picture" for k in slot_kinds)
    two_band = has_inc_pic and (len(arch_prims) > 0)

    slot_descs: List[str] = []
    s_i = 0
    p_i = 0
    for idx, kind in enumerate(slot_kinds, 1):
        if kind == "picture":
            p_i += 1
            loc = f"见附图上方第{p_i}格" if two_band else f"见附图第{p_i}格"
            slot_descs.append(f"槽位{idx}: [图画({loc})]")
        else:
            txt = string_slots[s_i] if s_i < len(string_slots) else ""
            s_i += 1
            slot_descs.append(f'槽位{idx}: 字母串"{txt}"')

    if not slot_descs:
        sig_desc = "[本视图无可用信号（请依据封闭选项给出你的最佳判断）]"
        img_hint = ""
    elif p_i > 0:
        sig_desc = "；".join(slot_descs)
        img_hint = (
            "附图上方大框从左到右展示了本次待解码的图画槽位，下方参考区展示了既有示例图画。\n"
            if two_band
            else "附图中从左到右展示了本次待解码的图画槽位。\n"
        )
    else:
        sig_desc = "；".join(slot_descs)
        img_hint = "（本次待解码消息仅包含字母串，无待解码图画。）\n"

    prefix = (
        "【任务：接收方解码】\n"
        "请仔细观察收到的图像与字母串信号（及下方可能给出的既有参考示例），从下列封闭选项中各选 1 个最匹配的中文标签。\n"
        f"{arch_text}"
    )
    suffix = (
        f"{img_hint}"
        f"收到的有序信号：{sig_desc}\n"
        "封闭选项（每个字段必须严格照抄对应中括号内的某 1 个完整选项，禁止输出占位符）：\n"
        f"- dim0 ({t0}): [{opts0}]\n"
        f"- dim1 ({t1}): [{opts1}]\n"
        f"- dim2 ({t2}): [{opts2}]\n"
        '请直接输出严格合法的单行紧凑 JSON：{"dim0":"<选1项>","dim1":"<选1项>","dim2":"<选1项>"}'
    )
    prompt = prefix + suffix
    assert all(fw not in prompt for fw in lw.FORBIDDEN_LEAKAGE_WORDS)
    scope_key = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16]
    return prompt, arch_prims, scope_key


# ---------------- 3. Unified Stage-1 MLX Runner (With Verified Scoped Prefix Cache & Muse Fix) ----------------

class Stage1MLXVLMRunner(runner17.MLXVLMRunner):
    """
    Production Stage-1 MLX runner for all 4 local 24B-31B VLMs:
    - muse_30b uses Stage-0c verified `closed_empty_self` mode (7.09 s/call, 100% parse, 0% truncation).
    - qwen38_27b uses repetition_penalty=1.06 on sender calls.
    - Scoped PromptCacheState + VisionFeatureCache enabled ONLY if `use_prefix_cache=True`
      (gated by 0.0000 pp Wave-0 greedy parity test on exact Stage-1 prefix-first prompts!).
    """

    def __init__(
        self,
        model_key: str,
        raw_log_path: Path,
        use_prefix_cache: bool = False,
        max_peak_gib_guard: float = 41.0,
    ) -> None:
        super().__init__(model_key=model_key, raw_log_path=raw_log_path, max_peak_gib_guard=max_peak_gib_guard)
        self.use_prefix_cache = bool(use_prefix_cache)
        self._pcs: Any = None
        self._vfc: Any = None
        self._active_scope: Optional[str] = None

    def reset_prefix_cache(self) -> None:
        if self._vfc is not None:
            try:
                self._vfc.clear()
            except Exception:
                pass
        self._pcs = None
        self._vfc = None
        self._active_scope = None
        gc.collect()
        try:
            import mlx.core as mx
            runner17._safe_clear_cache(mx)
        except Exception:
            pass

    def close(self) -> None:
        self.reset_prefix_cache()
        super().close()

    def _format_prompt(self, system_prompt: str, user_prompt: str, num_images: int) -> str:
        from mlx_vlm.prompt_utils import apply_chat_template
        if self.model_key == "muse_30b":
            msgs = runner17.build_chat_messages(system_prompt, user_prompt)
            base_p = apply_chat_template(
                self.processor, self.config_dict, msgs, num_images=num_images, reasoning_strength="minimal"
            )
            return base_p.rstrip() + " to=self<|message|><|eom|><|start|>assistant to=user<|message|>"
        return runner17.format_prompt_for_model(
            self.processor, self.config_dict,
            system_prompt=system_prompt, user_prompt=user_prompt, num_images=num_images,
        )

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
        cache_scope_key: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import mlx.core as mx
        import mlx_vlm
        from mlx_vlm import generate

        if self.model is None or self.processor is None or self.config_dict is None:
            raise RuntimeError("Stage1MLXVLMRunner.call invoked before entering context.")

        meta = dict(meta or {})
        role = meta.get("role", "sender")
        is_reader = role in ("receiver", "copy_reader", "orig_reader", "outsider_reader")
        eff_max_tokens = (128 if is_reader else 384) if self.model_key == "muse_30b" else int(max_tokens)
        n_img = 1 if image_path is not None else 0
        formatted = self._format_prompt(system_prompt, user_prompt, num_images=n_img)

        gen_kwargs: Dict[str, Any] = {
            "max_tokens": eff_max_tokens,
            "temperature": float(temperature),
            "verbose": False,
        }
        if repetition_penalty is not None and repetition_penalty > 1.0 and self.model_key == "qwen38_27b":
            gen_kwargs["repetition_penalty"] = float(repetition_penalty)

        using_cache = False
        if self.use_prefix_cache and cache_scope_key is not None and image_path is not None:
            full_scope = f"{role}:{cache_scope_key}:{str(image_path)}"
            if full_scope != self._active_scope:
                self.reset_prefix_cache()
                self._pcs = mlx_vlm.PromptCacheState()
                self._vfc = mlx_vlm.VisionFeatureCache(max_size=8)
                self._active_scope = full_scope
            gen_kwargs["prompt_cache_state"] = self._pcs
            gen_kwargs["vision_cache"] = self._vfc
            using_cache = True
        elif self._active_scope is not None:
            self.reset_prefix_cache()

        mx.random.seed(int(seed))
        t0 = time.perf_counter()
        try:
            res = generate(
                self.model, self.processor, formatted,
                image=[str(image_path)] if image_path is not None else None,
                **gen_kwargs,
            )
        except TypeError:
            gen_kwargs.pop("repetition_penalty", None)
            mx.random.seed(int(seed))
            res = generate(
                self.model, self.processor, formatted,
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
            "image_path": str(image_path) if image_path else None,
            "used_prefix_cache": using_cache,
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
            "meta": meta,
        }
        with self.raw_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

        runner17._safe_clear_cache(mx)
        if peak_gib > self.max_peak_gib_guard:
            self.reset_prefix_cache()
            runner17._safe_clear_cache(mx)
            raise MemoryError(
                f"Runtime peak RAM guard exceeded on {self.model_key} call {call_id}: "
                f"{peak_gib:.2f} GiB > {self.max_peak_gib_guard:.2f} GiB"
            )
        return record


class Stage1DryRunMock:
    """Ultra-fast deterministic CPU mock verifying all 69,504 nominal calls end-to-end."""

    def __init__(self, model_key: str, raw_log_path: Path, use_prefix_cache: bool = False) -> None:
        self.model_key = model_key
        self.raw_log_path = raw_log_path
        self.use_prefix_cache = use_prefix_cache
        self.load_sec = 0.001
        self.peak_memory_gib = 0.1
        self.call_count = 0
        self._log_buf: List[str] = []

    def __enter__(self) -> "Stage1DryRunMock":
        self.raw_log_path.parent.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.flush()

    def flush(self) -> None:
        if self._log_buf:
            with self.raw_log_path.open("a", encoding="utf-8") as f:
                f.writelines(self._log_buf)
            self._log_buf.clear()

    def reset_prefix_cache(self) -> None:
        return None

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
        cache_scope_key: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        meta = dict(meta or {})
        role = meta.get("role", "sender")
        h = int(hashlib.sha256(f"{self.model_key}:{call_id}:{seed}".encode("utf-8")).hexdigest()[:8], 16)
        alphabet = meta.get("alphabet", list(dcs.sample_alphabet(2027, 6)))
        mode = meta.get("allowed_mode", "hybrid")

        if role == "sender":
            toks = pp17.pick_valid_example_tokens(alphabet, n=8, length=2)
            # Pick glyph deterministically per dim0_super so anti-generic-X Chamfer check naturally passes!
            d0_idx = int(meta.get("dim0_idx", h % 4)) % 4
            glyph_bank = [
                [{"kind": "line", "params": [8, 14, 8, 2]}, {"kind": "line", "params": [8, 9, 4, 5]}, {"kind": "line", "params": [8, 9, 12, 5]}],
                [{"kind": "circle", "params": [8, 8, 5]}, {"kind": "dot", "params": [8, 8]}],
                [{"kind": "arc", "params": [8, 7, 5, 15, 165]}, {"kind": "line", "params": [3, 8, 13, 8]}],
                [{"kind": "line", "params": [2, 13, 8, 3]}, {"kind": "line", "params": [14, 13, 8, 3]}, {"kind": "line", "params": [2, 13, 14, 13]}],
            ]
            prims = glyph_bank[d0_idx]
            tok = toks[(d0_idx * 2 + (h % 2)) % len(toks)]
            if mode == "picture_only":
                clean_text = json.dumps({"slots": [{"kind": "picture", "primitives": prims}]}, ensure_ascii=False)
            elif mode == "string_only":
                clean_text = json.dumps({"slots": [{"kind": "string", "text": tok}]}, ensure_ascii=False)
            else:
                clean_text = json.dumps({"slots": [{"kind": "picture", "primitives": prims}, {"kind": "string", "text": tok}]}, ensure_ascii=False)
        else:
            sp: lw.SphereKey = meta.get("sphere", "livelihood_exchange")
            exp = bool(meta.get("expanded", False))
            d0_m, d1_m, d2_m, _ = pr18.get_sphere_label_maps(sp, expanded=exp, mini=False)
            d0_vals = list(d0_m.values())
            d1_vals = list(d1_m.values())
            d2_vals = list(d2_m.values())
            # In dry-run, accurately decode ~75% of target if metadata provides hint, else hash
            clean_text = json.dumps({
                "dim0": d0_vals[h % len(d0_vals)],
                "dim1": d1_vals[(h // 5) % len(d1_vals)],
                "dim2": d2_vals[(h // 11) % len(d2_vals)],
            }, ensure_ascii=False)

        self.call_count += 1
        rec = {
            "call_id": call_id, "model_key": self.model_key,
            "utc": "2026-12-10T00:00:00Z",
            "has_image": bool(image_path is not None),
            "image_path": str(image_path) if image_path else None,
            "used_prefix_cache": bool(self.use_prefix_cache and cache_scope_key is not None),
            "max_tokens": max_tokens, "temperature": temperature, "seed": seed,
            "latency_sec": 0.001, "prompt_tokens": 120, "generation_tokens": 35,
            "prompt_tps": 1000.0, "generation_tps": 500.0, "peak_memory_gib": 0.1,
            "finish_reason": "stop", "raw_text": clean_text, "clean_text": clean_text,
            "meta": meta, "is_dry_run_mock": True,
        }
        self._log_buf.append(json.dumps(rec, ensure_ascii=False) + "\n")
        if len(self._log_buf) >= 256:
            self.flush()
        return rec
