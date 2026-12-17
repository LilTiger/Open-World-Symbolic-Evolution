#!/usr/bin/env python3
"""
Route 2 v18: 4-Sphere Human Lifeworld Meaning Architecture (256 Base -> 512 Expanded Meanings).

Grounded in comparative grammatology, lexical typology, and cognitive psychology:
- Postgate, Wang & Wilkinson (1995, Antiquity 69:459-480) & Houston (2004, The First Writing):
  pristine early writing crystallized across economic rations, weather/ecology divination,
  human/royal/artisan agency, and calendrical/legal-ritual regulation.
- Goldwasser (2002, Prophets, Lovers and Giraffes) & Selz et al. (2017): semantic classifiers
  carve a full human lifeworld ontology ([TREE]/[BIRD]/[WATER]/[MOUNTAIN], [BOAT]/[HOUSE]/[TOOL]/[PERSON],
  [COMMODITIES], [RITUAL/LEGAL/TIME]).
- Tadmor, Haspelmath & Taylor (2010, Diachronica 27:226-246, WOLD): semantic fields differ
  systematically in cross-community borrowability (core nature/space/kinship vs cultural/legal/exchange).
- Fiske (1992, Psychol. Rev. 99:689-723): four elementary forms of human social relations.
- Rzymski et al. (2020, Sci. Data 7:13, CLICS³) & Winter et al. (2017, Interaction Studies 18:433-454):
  cross-domain sensory/spatial/abstract iconicity gradients.

Each sphere shares the exact GF(4) 3-way orthogonal 4x4x4 = 64 (Epoch I) -> 8x4x4 = 128 (Epoch II)
structure from dual_channel_schema.py:
- 4 spheres x 64 base = 256 Base Meanings (192 seen + 64 Latin-square unseen holdouts)
- 4 spheres x 128 expanded = 512 Expanded Meanings (384 seen + 128 unseen holdouts, ZERO Epoch I->II leakage)
- Plus Swapped-Depictability Control (64 states) and Scrambled-Taxon Control (128 states per sphere).
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Sequence, Tuple

import numpy as np

_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

import dual_channel_schema as dcs  # noqa: E402

SphereKey = Literal["livelihood_exchange", "nature_ecology", "kinship_action", "time_law"]

FORBIDDEN_LEAKAGE_WORDS: Tuple[str, ...] = (
    "文字", "泥版", "象形", "形声", "会意", "假借", "指事", "甲骨", "楔形", "历史", "语音",
    "意符", "声符", "表意", "表音", "古埃及", "苏美尔", "汉字演化", "巴别塔",
)


@dataclass(frozen=True)
class SphereSpec:
    key: SphereKey
    name_zh: str
    name_en: str
    literature_anchor: str
    dim_titles_zh: Tuple[str, str, str]
    dim_titles_en: Tuple[str, str, str]
    dim0_base: Tuple[str, str, str, str]
    dim0_base_zh: Dict[str, str]
    dim0_expanded: Dict[str, Tuple[str, str]]
    dim0_expanded_zh: Dict[str, str]
    dim1_vals: Tuple[str, str, str, str]
    dim1_zh: Dict[str, str]
    dim2_vals: Tuple[str, str, str, str]
    dim2_zh: Dict[str, str]


SPHERE_SPECS: Dict[SphereKey, SphereSpec] = {
    "livelihood_exchange": SphereSpec(
        key="livelihood_exchange",
        name_zh="生计与物资交换域",
        name_en="Livelihood & Exchange",
        literature_anchor="Uruk administrative ledgers (Damerow 2006; Woods 2010; Tadmor et al. 2010 Possession/Exchange)",
        dim_titles_zh=("物品", "数量", "交割方式"),
        dim_titles_en=("Commodity", "Quantity", "Exchange Obligation"),
        dim0_base=("barley", "sheep", "vessel", "ox"),
        dim0_base_zh={"barley": "大麦", "sheep": "绵羊", "vessel": "陶罐", "ox": "耕牛"},
        dim0_expanded={
            "barley": ("barley_raw", "barley_malt"),
            "sheep": ("sheep_ram", "sheep_ewe"),
            "vessel": ("vessel_oil", "vessel_wine"),
            "ox": ("ox_plow", "ox_beef"),
        },
        dim0_expanded_zh={
            "barley_raw": "原粮大麦",
            "barley_malt": "酿酒麦芽",
            "sheep_ram": "公羊",
            "sheep_ewe": "母羊",
            "vessel_oil": "储油罐",
            "vessel_wine": "储酒罐",
            "ox_plow": "犁田耕牛",
            "ox_beef": "肉用菜牛",
        },
        dim1_vals=("one", "two", "five", "ten"),
        dim1_zh={"one": "1份", "two": "2份", "five": "5份", "ten": "10份"},
        dim2_vals=("pay_now", "credit", "gift", "deposit"),
        dim2_zh={"pay_now": "当场结清", "credit": "延期赊账", "gift": "礼仪赠予", "deposit": "代为寄存"},
    ),
    "nature_ecology": SphereSpec(
        key="nature_ecology",
        name_zh="自然生态与空间方位域",
        name_en="Nature, Ecology & Space",
        literature_anchor="Oracle-bone ecology & Egyptian natural classifiers (Postgate et al. 1995; Goldwasser 2002; Rzymski et al. 2020 CLICS3)",
        dim_titles_zh=("自然景物", "空间方位", "认识与处置态"),
        dim_titles_en=("Natural Kind", "Spatial Relation", "Epistemic/Ecological Act"),
        dim0_base=("tree", "bird", "water", "mountain"),
        dim0_base_zh={"tree": "林木", "bird": "飞鸟", "water": "水域", "mountain": "山石"},
        dim0_expanded={
            "tree": ("tree_pine", "tree_fruit"),
            "bird": ("bird_waterfowl", "bird_raptor"),
            "water": ("water_river", "water_lake"),
            "mountain": ("mountain_peak", "mountain_cave"),
        },
        dim0_expanded_zh={
            "tree_pine": "松柏针叶木",
            "tree_fruit": "果木阔叶树",
            "bird_waterfowl": "水禽游鸟",
            "bird_raptor": "猛禽飞鹰",
            "water_river": "流动江河",
            "water_lake": "静水湖泽",
            "mountain_peak": "险峻山峰",
            "mountain_cave": "岩洞丘陵",
        },
        dim1_vals=("above", "below", "inside", "across"),
        dim1_zh={"above": "上方高处", "below": "下方低处", "inside": "内部腹地", "across": "对岸远端"},
        dim2_vals=("observed", "rumored", "favorable", "forbidden"),
        dim2_zh={"observed": "亲见确认", "rumored": "传闻预警", "favorable": "祈顺宜行", "forbidden": "禁忌封锁"},
    ),
    "kinship_action": SphereSpec(
        key="kinship_action",
        name_zh="人物车舟与社会关系域",
        name_en="Mobile Social Agents, Vessels & Relational Action",
        literature_anchor="Egyptian person/vessel classifiers & adapted Fiske four relational models (Goldwasser 2002; Ilin-Tomich 2025; Fiske 1992)",
        dim_titles_zh=("人物与舟车", "行动态势", "社会关系准则"),
        dim_titles_en=("Agent/Carrier", "Motion/Action State", "Relational Model"),
        dim0_base=("boat", "cart", "hunter", "person"),
        dim0_base_zh={"boat": "舟船", "cart": "车辇", "hunter": "猎手", "person": "行人"},
        dim0_expanded={
            "boat": ("boat_canoe", "boat_cargo"),
            "cart": ("cart_ox", "cart_chariot"),
            "hunter": ("hunter_archer", "hunter_fisher"),
            "person": ("person_elder", "person_envoy"),
        },
        dim0_expanded_zh={
            "boat_canoe": "轻便独木舟",
            "boat_cargo": "远航载货船",
            "cart_ox": "载粮牛车",
            "cart_chariot": "双轮战车",
            "hunter_archer": "持弓猎手",
            "hunter_fisher": "撒网渔夫",
            "person_elder": "族中长者",
            "person_envoy": "远行信使",
        },
        dim1_vals=("stationary", "approaching", "departing", "carrying"),
        dim1_zh={"stationary": "原地停驻", "approaching": "迎面而来", "departing": "向外远行", "carrying": "负重行进"},
        dim2_vals=("communal", "authority", "equality", "pact"),
        dim2_zh={"communal": "共享互助", "authority": "尊长指令", "equality": "对等轮换", "pact": "招募盟约"},
    ),
    "time_law": SphereSpec(
        key="time_law",
        name_zh="时空节律与礼法裁断域",
        name_en="Time, Civic Markers & Law",
        literature_anchor="Mesoamerican calendrical stelae, ritual instruments & WOLD Law/Religion (Houston 2004; Postgate et al. 1995; Tadmor et al. 2010)",
        dim_titles_zh=("礼法与计时物", "时间阶段", "礼法裁断效力"),
        dim_titles_en=("Civic/Time Anchor", "Temporal Phase", "Legal/Ritual Force"),
        dim0_base=("scale", "celestial", "stele", "drum"),
        dim0_base_zh={"scale": "天平", "celestial": "日月", "stele": "石碑", "drum": "钟鼓"},
        dim0_expanded={
            "scale": ("scale_grain", "scale_metal"),
            "celestial": ("celestial_sun", "celestial_moon"),
            "stele": ("stele_boundary", "stele_oath"),
            "drum": ("drum_warning", "drum_ritual"),
        },
        dim0_expanded_zh={
            "scale_grain": "量粮木秤",
            "scale_metal": "称金铜秤",
            "celestial_sun": "朝日日晷",
            "celestial_moon": "夜空弦月",
            "stele_boundary": "地界石碑",
            "stele_oath": "盟誓石柱",
            "drum_warning": "示警战鼓",
            "drum_ritual": "礼乐编钟",
        },
        dim1_vals=("dawn_start", "peak_mid", "waning_late", "ended_close"),
        dim1_zh={"dawn_start": "初起", "peak_mid": "正盛", "waning_late": "将尽", "ended_close": "已终"},
        dim2_vals=("ratify", "penalize", "pardon", "appeal"),
        dim2_zh={"ratify": "立约生效", "penalize": "违约追责", "pardon": "赦免解除", "appeal": "待决复议"},
    ),
}

SPHERE_KEYS: Tuple[SphereKey, ...] = (
    "livelihood_exchange",
    "nature_ecology",
    "kinship_action",
    "time_law",
)


@dataclass(frozen=True)
class LifeworldState:
    sphere: SphereKey
    meaning_id: str
    dim0_super: str
    dim0_sub: str
    dim1_val: str
    dim2_val: str
    is_holdout: bool
    zipf_tier: Literal["high", "mid", "low", "holdout"]


def build_sphere_64_world(sphere: SphereKey, seed: int) -> List[LifeworldState]:
    """
    Build a 4x4x4 = 64 state world for a given Human Lifeworld Sphere with exact 3-way GF(4)
    orthogonality across dim0, dim1, and dim2:
    - holdout: 16 (4 per dim0, 4 per dim1, 4 per dim2)
    - high:    12 (3 per dim0, 3 per dim1, 3 per dim2)
    - mid:     16 (4 per dim0, 4 per dim1, 4 per dim2)
    - low:     20 (5 per dim0, 5 per dim1, 5 per dim2)
    """
    spec = SPHERE_SPECS[sphere]
    layer_cube, trans_mask = dcs._build_orthogonal_layer_cube(seed)
    trans_layer = int(layer_cube[trans_mask][0])
    other_layers = [l for l in range(4) if l != trans_layer]
    hold_layer, mid_layer, low_layer = other_layers[0], other_layers[1], other_layers[2]

    states: List[LifeworldState] = []
    for i in range(4):
        for j in range(4):
            for k in range(4):
                lv = int(layer_cube[i, j, k])
                if lv == hold_layer:
                    is_h, tier = True, "holdout"
                elif lv == mid_layer:
                    is_h, tier = False, "mid"
                elif lv == low_layer or trans_mask[i, j, k]:
                    is_h, tier = False, "low"
                else:
                    is_h, tier = False, "high"
                d0 = spec.dim0_base[i]
                d1 = spec.dim1_vals[j]
                d2 = spec.dim2_vals[k]
                states.append(LifeworldState(
                    sphere=sphere,
                    meaning_id=f"{sphere}:{d0}__{d1}__{d2}",
                    dim0_super=d0,
                    dim0_sub=d0,
                    dim1_val=d1,
                    dim2_val=d2,
                    is_holdout=is_h,
                    zipf_tier=tier,  # type: ignore[arg-type]
                ))
    states.sort(key=lambda s: s.meaning_id)
    return states


def build_sphere_128_world(
    sphere: SphereKey,
    seed: int,
    scramble_taxa: bool = False,
) -> List[LifeworldState]:
    """
    Epoch II open-world expansion (64 -> 128 states) within a sphere:
    - Inherits exact (is_holdout, zipf_tier) from build_sphere_64_world(sphere, seed) for BOTH sub-types.
    - Guarantees ZERO Epoch I -> II holdout leakage and exact 24:32:40 Zipf continuity.
    - When scramble_taxa=True, applies a per-seed derangement across distinct original basic-level classes.
    """
    spec = SPHERE_SPECS[sphere]
    base_states = build_sphere_64_world(sphere, seed=seed)
    base_lookup = {(s.dim0_super, s.dim1_val, s.dim2_val): (s.is_holdout, s.zipf_tier) for s in base_states}

    if scramble_taxa:
        rng = np.random.default_rng(seed + 4099)
        firsts = [spec.dim0_expanded[g][0] for g in spec.dim0_base]
        seconds = [spec.dim0_expanded[g][1] for g in spec.dim0_base]
        derangements = [
            (1, 0, 3, 2), (1, 2, 3, 0), (1, 3, 0, 2),
            (2, 0, 3, 1), (2, 3, 0, 1), (2, 3, 1, 0),
            (3, 0, 1, 2), (3, 2, 0, 1), (3, 2, 1, 0),
        ]
        perm = derangements[int(rng.integers(0, len(derangements)))]
        sub_to_super = {}
        for idx, (f_sub, p_idx) in enumerate(zip(firsts, perm)):
            sub_to_super[f_sub] = f"pseudo_{idx}"
            sub_to_super[seconds[p_idx]] = f"pseudo_{idx}"
    else:
        sub_to_super = {sub: sup for sup, pair in spec.dim0_expanded.items() for sub in pair}

    states: List[LifeworldState] = []
    for orig_sup, pair in spec.dim0_expanded.items():
        for sub in pair:
            assigned_super = sub_to_super[sub]
            for d1 in spec.dim1_vals:
                for d2 in spec.dim2_vals:
                    is_h, tier = base_lookup[(orig_sup, d1, d2)]
                    states.append(LifeworldState(
                        sphere=sphere,
                        meaning_id=f"{sphere}:{sub}__{d1}__{d2}",
                        dim0_super=assigned_super,
                        dim0_sub=sub,
                        dim1_val=d1,
                        dim2_val=d2,
                        is_holdout=is_h,
                        zipf_tier=tier,
                    ))
    states.sort(key=lambda s: s.meaning_id)
    return states


def build_all_4spheres_base_256(seed: int = 2027) -> Dict[SphereKey, List[LifeworldState]]:
    return {sp: build_sphere_64_world(sp, seed=seed + idx * 17) for idx, sp in enumerate(SPHERE_KEYS)}


def build_all_4spheres_expanded_512(seed: int = 2027) -> Dict[SphereKey, List[LifeworldState]]:
    return {sp: build_sphere_128_world(sp, seed=seed + idx * 17, scramble_taxa=False) for idx, sp in enumerate(SPHERE_KEYS)}


def build_sphere_mini_16_and_32(
    sphere: SphereKey,
) -> Tuple[List[LifeworldState], List[LifeworldState], List[LifeworldState], List[LifeworldState]]:
    """
    Compact 16-state (2 dim0 x 2 dim1 x 4 dim2) and 32-state (4 sub-dim0 x 2 dim1 x 4 dim2)
    world for fast Stage-0b calibration within ANY of the 4 Human Lifeworld Spheres.
    """
    spec = SPHERE_SPECS[sphere]
    d0s = spec.dim0_base[:2]
    d1s = (spec.dim1_vals[0], spec.dim1_vals[2])
    d2s = spec.dim2_vals

    seen16: List[LifeworldState] = []
    hold16: List[LifeworldState] = []
    lookup: Dict[Tuple[str, str, str], Tuple[bool, Literal["high", "mid", "low", "holdout"]]] = {}
    for gi, g in enumerate(d0s):
        for qi, q in enumerate(d1s):
            for ti, tx in enumerate(d2s):
                is_h = (
                    (gi == 0 and qi == 0 and ti == 0)
                    or (gi == 0 and qi == 1 and ti == 1)
                    or (gi == 1 and qi == 0 and ti == 2)
                    or (gi == 1 and qi == 1 and ti == 3)
                )
                is_high = (
                    (gi == 1 and qi == 1 and ti == 0)
                    or (gi == 1 and qi == 0 and ti == 1)
                    or (gi == 0 and qi == 1 and ti == 2)
                    or (gi == 0 and qi == 0 and ti == 3)
                )
                tier: Literal["high", "mid", "low", "holdout"] = "holdout" if is_h else ("high" if is_high else "low")
                lookup[(g, q, tx)] = (is_h, tier)
                st = LifeworldState(
                    sphere=sphere,
                    meaning_id=f"{sphere}:{g}__{q}__{tx}",
                    dim0_super=g,
                    dim0_sub=g,
                    dim1_val=q,
                    dim2_val=tx,
                    is_holdout=is_h,
                    zipf_tier=tier,
                )
                (hold16 if is_h else seen16).append(st)

    seen32: List[LifeworldState] = []
    hold32: List[LifeworldState] = []
    for sup in d0s:
        for sub in spec.dim0_expanded[sup]:
            for q in d1s:
                for tx in d2s:
                    is_h, tier = lookup[(sup, q, tx)]
                    st = LifeworldState(
                        sphere=sphere,
                        meaning_id=f"{sphere}:{sub}__{q}__{tx}",
                        dim0_super=sup,
                        dim0_sub=sub,
                        dim1_val=q,
                        dim2_val=tx,
                        is_holdout=is_h,
                        zipf_tier=tier,
                    )
                    (hold32 if is_h else seen32).append(st)

    return seen16, hold16, seen32, hold32


def verify_all_labels_neutral() -> Tuple[bool, List[str]]:
    hits: List[str] = []
    for sp, spec in SPHERE_SPECS.items():
        all_zh = (
            list(spec.dim_titles_zh)
            + list(spec.dim0_base_zh.values())
            + list(spec.dim0_expanded_zh.values())
            + list(spec.dim1_zh.values())
            + list(spec.dim2_zh.values())
        )
        for text in all_zh:
            for fw in FORBIDDEN_LEAKAGE_WORDS:
                if fw in text:
                    hits.append(f"{sp}:{text} contains {fw}")
    return len(hits) == 0, hits


def lifeworld_summary_sha256(seed: int = 2027) -> str:
    w512 = build_all_4spheres_expanded_512(seed=seed)
    chunks = []
    for sp in SPHERE_KEYS:
        for s in w512[sp]:
            chunks.append(f"{s.meaning_id}:{s.dim0_super}:{int(s.is_holdout)}:{s.zipf_tier}")
    return hashlib.sha256("|".join(chunks).encode("utf-8")).hexdigest()
