#!/usr/bin/env python3
"""
Pure-CPU dual-channel message schema, meaning worlds (64 / 128 / Scrambled-Taxon / Swapped),
strictly 3-way orthogonal Zipfian frequency stratification, anti-eviction 24-record archive,
real-word/pinyin/digit/Roman-numeral string blocker, cost calculator, and Counterfactual
Radical-Swap probe builder for Route 2 v17.

STRICT HARDWARE & METHODOLOGY REDLINES:
- 100% pure CPU (stdlib + numpy + PIL); zero MLX/torch imports, zero model loading.
- Zero Route-1 overlap (cooperative referential accuracy minus sign cost only).
- Unrestricted 1..4 char string space over per-block 6-consonant meaningless alphabet (1,554 forms).
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

_V15_DIR = Path(__file__).resolve().parent
if str(_V15_DIR) not in sys.path:
    sys.path.insert(0, str(_V15_DIR))
import clay_tablet_schema as cts  # noqa: E402


# ---------------- 1. Per-Block 6-Consonant Meaningless Alphabet & Blocker ----------------

# Exclude Roman-numeral consonants (c, d, l, m, v, x) so 100% of 1-letter codes from any
# sampled 6-consonant alphabet are valid and unimpeded for Zipf compression (14 choose 6 = 3,003 blocks).
SAFE_CONSONANT_POOL = tuple("bfghjknpqrstwz")

BLOCKED_STRINGS = frozenset({
    # Common 2-3 letter English words & abbreviations
    "ok", "no", "go", "do", "up", "in", "on", "to", "by", "of", "or", "if", "is", "it", "as", "at",
    "be", "we", "he", "me", "my", "so", "us", "ox", "vs", "id", "ai", "ml", "tv", "pc", "uk", "cn",
    "gb", "kg", "km", "cm", "mm", "hr", "pm", "am", "bc", "ad", "dr", "mr", "ms", "st", "rd", "jr",
    # Roman numerals (including consonant-only numerals up to 4 chars)
    "i", "v", "x", "l", "c", "d", "m",
    "ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi", "xii", "xv", "xx",
    "xl", "lx", "xc", "cx", "cl", "cd", "dc", "dl", "cm", "mc", "md", "mx", "mv", "lv", "vl",
    "cc", "dd", "ll", "vv", "xxx", "ccc", "mmm", "dcc", "clx", "cxl", "dcl", "mdc", "mcm",
    # Common English words / task words / Sumerian transliterations / pinyin
    "one", "two", "ten", "six", "box", "cow", "pot", "jar", "pay", "owe", "tax", "buy", "bad",
    "big", "new", "old", "yes", "not", "and", "the", "for", "get", "set", "put", "run", "man", "sun",
    "bar", "car", "van", "bus", "pig", "dog", "cat", "ram", "ewe", "sow", "cup", "jug", "urn",
    "ba", "pa", "ma", "fa", "da", "ta", "na", "la", "ga", "ka", "ha", "za", "ca", "sa", "wa", "ya",
    "bo", "po", "mo", "fo", "de", "te", "ne", "le", "ge", "ke", "he", "ze", "ce", "se", "wu", "yu",
    "bu", "pu", "mu", "fu", "du", "tu", "nu", "lu", "gu", "ku", "hu", "zu", "cu", "su", "yi", "er",
    "san", "si", "liu", "qi", "jiu", "shi", "niu", "yang", "mai", "guan", "che", "chuan",
    "she", "udu", "dug", "gu", "ding", "gish", "ki", "dish",
    "msg", "str", "pic", "img", "qty", "num", "cnt", "val", "pos", "neg", "max", "min", "avg",
})


def sample_alphabet(seed: int, k: int = 6) -> Tuple[str, ...]:
    """Deterministically draw k meaningless consonants shared by a family block of sister lineages."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(SAFE_CONSONANT_POOL), size=k, replace=False)
    return tuple(sorted(SAFE_CONSONANT_POOL[i] for i in idx))


def validate_letter_string(
    s: str,
    alphabet: Sequence[str],
    max_len: int = 4,
) -> Tuple[bool, str]:
    """Validate a discrete string slot against alphabet membership, length, digits, and blocklist."""
    if not isinstance(s, str):
        return False, "not_str"
    s_clean = s.strip().lower()
    if not (1 <= len(s_clean) <= max_len):
        return False, f"length_out_of_range:{len(s_clean)}"
    if re.search(r"[0-9]", s_clean):
        return False, "contains_digit"
    if not s_clean.isascii() or not s_clean.isalpha():
        return False, "non_ascii_alpha"
    allowed = set(alphabet)
    if any(ch not in allowed for ch in s_clean):
        return False, "outside_alphabet"
    if s_clean in BLOCKED_STRINGS:
        return False, f"blocked_word:{s_clean}"
    return True, "ok"


# ---------------- 2. Hybrid 1..3-Slot Message & Cost Calculator ----------------

@dataclass(frozen=True)
class MessageSlot:
    kind: Literal["picture", "string"]
    tablet: Optional[cts.TabletSpec] = None
    text: Optional[str] = None

    def validate(self, alphabet: Sequence[str], max_str_len: int = 4) -> Tuple[bool, str]:
        if self.kind == "picture":
            if self.tablet is None or self.text is not None:
                return False, "picture_slot_invalid_fields"
            try:
                self.tablet.validate()
            except Exception as exc:
                return False, f"tablet_invalid:{exc}"
            # Note: Stage-0 8-transform visual OCR/template gate hooks in at render time (pixel level)
            return True, "ok"
        if self.kind == "string":
            if self.text is None or self.tablet is not None:
                return False, "string_slot_invalid_fields"
            return validate_letter_string(self.text, alphabet=alphabet, max_len=max_str_len)
        return False, f"unknown_kind:{self.kind}"


@dataclass(frozen=True)
class HybridMessage:
    slots: Tuple[MessageSlot, ...]

    def validate(
        self,
        alphabet: Sequence[str],
        max_slots: int = 3,
        max_str_len: int = 4,
        allow_empty: bool = False,
    ) -> Tuple[bool, str]:
        min_slots = 0 if allow_empty else 1
        if not (min_slots <= len(self.slots) <= max_slots):
            return False, f"slot_count_out_of_range:{len(self.slots)}"
        for idx, slot in enumerate(self.slots):
            ok, reason = slot.validate(alphabet=alphabet, max_str_len=max_str_len)
            if not ok:
                return False, f"slot_{idx}:{reason}"
        return True, "ok"

    def cost(self, kappa: float = 1.0) -> float:
        """Total message cost = sum(stroke_cost for picture slots) + sum(kappa * len(text) for string slots)."""
        total = 0.0
        for slot in self.slots:
            if slot.kind == "picture":
                assert slot.tablet is not None
                sc = cts.stroke_cost(slot.tablet)
                total += float(sc["stroke_cost"] if isinstance(sc, dict) else sc)
            else:
                assert slot.text is not None
                total += float(kappa) * len(slot.text.strip())
        return round(total, 4)

    def mask_view(self, view: Literal["full", "picture_only", "string_only"]) -> "HybridMessage":
        """Create masked views for 3-view synergistic mutual information probing (may be empty if channel absent)."""
        if view == "full":
            return self
        keep_kind = "picture" if view == "picture_only" else "string"
        kept = tuple(s for s in self.slots if s.kind == keep_kind)
        return HybridMessage(slots=kept)


def cooperative_payoff(
    correct_dims: float,
    message_cost: float,
    cost_weight: float = 0.05,
) -> float:
    """Pure cooperative referential payoff (ZERO Route-1 Stag-Hunt or defection payoff)."""
    return round(float(correct_dims) - float(cost_weight) * float(message_cost), 4)


def swap_visual_classifier(
    msg_a: HybridMessage,
    msg_b: HybridMessage,
    require_shared_string: bool = True,
) -> Tuple[HybridMessage, HybridMessage]:
    """
    Epoch II Counterfactual Radical-Swap Probe:
    Keep string slots fixed and swap the single picture classifier slot between two co-string messages.
    Enforces exactly 1 picture slot per message and (by default) identical string slots across the pair.
    """
    pic_idxs_a = [i for i, s in enumerate(msg_a.slots) if s.kind == "picture"]
    pic_idxs_b = [i for i, s in enumerate(msg_b.slots) if s.kind == "picture"]
    if len(pic_idxs_a) != 1 or len(pic_idxs_b) != 1:
        raise ValueError(
            f"Radical-swap probe requires exactly 1 picture slot per message; got {len(pic_idxs_a)} and {len(pic_idxs_b)}."
        )
    if require_shared_string:
        strs_a = tuple(s.text for s in msg_a.slots if s.kind == "string")
        strs_b = tuple(s.text for s in msg_b.slots if s.kind == "string")
        if not strs_a or strs_a != strs_b:
            raise ValueError(f"Radical-swap probe requires identical non-empty string slots; got {strs_a} vs {strs_b}.")
    ia, ib = pic_idxs_a[0], pic_idxs_b[0]
    slots_a = list(msg_a.slots)
    slots_b = list(msg_b.slots)
    slots_a[ia], slots_b[ib] = slots_b[ib], slots_a[ia]
    return HybridMessage(slots=tuple(slots_a)), HybridMessage(slots=tuple(slots_b))


# ---------------- 3. Meaning Worlds (64 Base / 128 Expanded / Scrambled-Taxon / Swapped) ----------------

BASE_GOODS = ("barley", "sheep", "vessel", "ox")
BASE_QUANTITIES = ("one", "two", "five", "ten")
BASE_TRANSACTIONS = ("pay_now", "credit", "gift", "deposit")

EXPANDED_GOODS_NATURAL: Dict[str, Tuple[str, str]] = {
    "barley": ("barley_raw", "barley_malt"),
    "sheep": ("sheep_ram", "sheep_ewe"),
    "vessel": ("vessel_oil", "vessel_wine"),
    "ox": ("ox_plow", "ox_beef"),
}

SWAPPED_SERVICES = ("guarantee", "arbitration", "accounting", "notice")
SWAPPED_TRANSPORTS = ("cart", "boat", "porter", "donkey")


@dataclass(frozen=True)
class MeaningState:
    meaning_id: str
    dim0_super: str       # superordinate good (or service in swapped world, or pseudo_g in scrambled control)
    dim0_sub: str         # exact good or sub-type
    dim1_qty: str
    dim2_tx: str          # transaction (or transport in swapped world)
    is_holdout: bool
    zipf_tier: Literal["high", "mid", "low", "holdout"]


def _build_orthogonal_layer_cube(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct a 4x4x4 cube partitioned into 4 mutually orthogonal Latin-square layers L0..L3
    (each layer has size 16 with exact 4 occurrences of every i, j, k), plus a 4-cell transversal
    inside L3 (exact 1 occurrence of every i, j, k).
    Layer assignment:
      L0 (16) -> holdout (4 per i, 4 per j, 4 per k)
      L1 (16) -> mid     (4 per i, 4 per j, 4 per k)
      L2 (16) -> low     (4 per i, 4 per j, 4 per k)
      L3 transversal (4) -> low (+1 per i, j, k => total low = 20, exact 5 per i, j, k)
      L3 remainder (12)  -> high (exact 3 per i, j, k)
    """
    rng = np.random.default_rng(seed)
    p_i = rng.permutation(4)
    p_j = rng.permutation(4)
    p_k = rng.permutation(4)
    p_l = rng.permutation(4)

    # Canonical orthogonal cube: layer(i,j,k) = (i + j + k) % 4
    # Transversal inside layer L=3: {(t, t, (3 - 2*t) % 4) for t in 0..3}? Wait: 2*t mod 4 repeats!
    # In Z_4, a transversal of i+j+k = 3 exists using GF(4) (Klein 4-group XOR!) instead of Z_4!
    # Under XOR (i ^ j ^ k), EVERY layer has 4 disjoint transversals! Proof:
    # Let layer = i ^ j ^ k. Pick a permutation pi of {0..3} with no repeated (pi(i) ^ i):
    # Specifically, multiplication by 2 in GF(4): map = [0, 2, 3, 1].
    # Check: i=0 -> j=0, k=3 (0^0^3=3); i=1 -> j=2, k=0 (1^2^0=3); i=2 -> j=3, k=2? Wait: 2^3=1, 1^2=3 -> k=2 repeats!
    # Let's check GF(4) multiplication explicitly:
    # GF(4) mul by alpha: 0->0, 1->2, 2->3, 3->1. Notice i ^ mul2(i) = [0, 3, 1, 2] which IS a bijection!
    # So k(i) = 3 ^ (i ^ mul2(i)) = [3, 0, 2, 1] -> ALL FOUR k VALUES DISTINCT!
    # Verify:
    #   i=0, j=0, k=3 -> 0^0^3 = 3
    #   i=1, j=2, k=0 -> 1^2^0 = 3
    #   i=2, j=3, k=2 -> wait 2^3^2 = 3, k=2 vs i=3, j=1, k=1 -> 3^1^1=3? Check:
    #   i^mul2(i) = [0^0=0, 1^2=3, 2^3=1, 3^1=2] -> 3 ^ [0,3,1,2] = [3, 0, 2, 1]!
    #   Check (i, j, k): (0,0,3)->0^0^3=3; (1,2,0)->1^2^0=3; (2,3,2)->2^3^2=3? Wait 2^3=1, 1^2=3!
    #   Wait: k values are [3, 0, 2, 1] -> ALL 4 DISTINCT! Let's check (3,1,1): 3^1=2, 2^1=3 -> k=1!
    #   YES! i={0,1,2,3}, j={0,2,3,1}, k={3,0,2,1} — ALL 4 DISTINCT IN EVERY AXIS AND ALL IN LAYER 3!!
    mul2 = [0, 2, 3, 1]
    canon_transversal = {(t, mul2[t], 3 ^ t ^ mul2[t]) for t in range(4)}

    layer_cube = np.zeros((4, 4, 4), dtype=int)
    trans_mask = np.zeros((4, 4, 4), dtype=bool)
    for ci in range(4):
        for cj in range(4):
            for ck in range(4):
                cl = ci ^ cj ^ ck
                i, j, k = int(p_i[ci]), int(p_j[cj]), int(p_k[ck])
                layer_cube[i, j, k] = int(p_l[cl])
                if (ci, cj, ck) in canon_transversal:
                    trans_mask[i, j, k] = True
    return layer_cube, trans_mask


def build_base_64_world(seed: int, swapped: bool = False) -> List[MeaningState]:
    """
    Build the 4x4x4 = 64 meaning world with EXACT 3-way orthogonality across dim0, dim1, AND dim2:
    - Holdout: 16 states (exact 4 per dim0, 4 per dim1, 4 per dim2)
    - High:    12 states (exact 3 per dim0, 3 per dim1, 3 per dim2)
    - Mid:     16 states (exact 4 per dim0, 4 per dim1, 4 per dim2)
    - Low:     20 states (exact 5 per dim0, 5 per dim1, 5 per dim2)
    """
    dim0_vals = SWAPPED_SERVICES if swapped else BASE_GOODS
    dim2_vals = SWAPPED_TRANSPORTS if swapped else BASE_TRANSACTIONS
    layer_cube, trans_mask = _build_orthogonal_layer_cube(seed)

    # Identify which permuted layer label holds the transversal
    trans_layer = int(layer_cube[trans_mask][0])
    other_layers = [l for l in range(4) if l != trans_layer]
    hold_layer, mid_layer, low_layer = other_layers[0], other_layers[1], other_layers[2]

    states: List[MeaningState] = []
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
                states.append(MeaningState(
                    meaning_id=f"{dim0_vals[i]}__{BASE_QUANTITIES[j]}__{dim2_vals[k]}",
                    dim0_super=dim0_vals[i],
                    dim0_sub=dim0_vals[i],
                    dim1_qty=BASE_QUANTITIES[j],
                    dim2_tx=dim2_vals[k],
                    is_holdout=is_h,
                    zipf_tier=tier,  # type: ignore[arg-type]
                ))
    states.sort(key=lambda s: s.meaning_id)
    return states


def build_expanded_128_world(seed: int, scramble_taxa: bool = False) -> List[MeaningState]:
    """
    Epoch II: Expand 64 -> 128 meanings (96 seen + 32 holdout) directly inheriting exact
    (is_holdout, zipf_tier) from build_base_64_world(seed) for BOTH sub-types of each original good.
    Guarantees:
    - ZERO Epoch I holdout leakage into Epoch II training!
    - Exact 24 high / 32 mid / 40 low Zipf continuity (exact 2x of Epoch I)!
    - If scramble_taxa=True (II-C control), randomly re-pairs sub-types across strictly distinct
      original superordinate goods per seed (derangement).
    """
    base_states = build_base_64_world(seed=seed, swapped=False)
    base_lookup = {(s.dim0_super, s.dim1_qty, s.dim2_tx): (s.is_holdout, s.zipf_tier) for s in base_states}

    if scramble_taxa:
        rng = np.random.default_rng(seed + 4099)
        firsts = [EXPANDED_GOODS_NATURAL[g][0] for g in BASE_GOODS]
        seconds = [EXPANDED_GOODS_NATURAL[g][1] for g in BASE_GOODS]
        # Sample a uniform random derangement of {0,1,2,3} so every pseudo-class mixes two distinct original goods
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
        sub_to_super = {sub: sup for sup, pair in EXPANDED_GOODS_NATURAL.items() for sub in pair}

    states: List[MeaningState] = []
    for orig_good, pair in EXPANDED_GOODS_NATURAL.items():
        for sub in pair:
            assigned_super = sub_to_super[sub]
            for q in BASE_QUANTITIES:
                for tx in BASE_TRANSACTIONS:
                    is_h, tier = base_lookup[(orig_good, q, tx)]
                    states.append(MeaningState(
                        meaning_id=f"{sub}__{q}__{tx}",
                        dim0_super=assigned_super,
                        dim0_sub=sub,
                        dim1_qty=q,
                        dim2_tx=tx,
                        is_holdout=is_h,
                        zipf_tier=tier,
                    ))
    states.sort(key=lambda s: s.meaning_id)
    return states


def sample_zipf_interaction_schedule(
    seen_states: Sequence[MeaningState],
    n_interactions: int,
    seed: int,
) -> List[MeaningState]:
    """Sample interactions with 50% high / 33% mid / 17% low Zipf tier weights."""
    rng = np.random.default_rng(seed)
    by_tier = {
        "high": [s for s in seen_states if s.zipf_tier == "high"],
        "mid": [s for s in seen_states if s.zipf_tier == "mid"],
        "low": [s for s in seen_states if s.zipf_tier == "low"],
    }
    weights = np.array([0.50, 0.33, 0.17])
    weights = weights / weights.sum()
    tiers = rng.choice(["high", "mid", "low"], size=n_interactions, p=weights)
    return [by_tier[str(t)][int(rng.integers(0, len(by_tier[str(t)])))] for t in tiers]


def sample_stratified_archive(
    seen_states: Sequence[MeaningState],
    archive_size: int = 24,
    seed: int = 2027,
) -> List[MeaningState]:
    """
    Anti-eviction stratified cultural archive:
    1) Guarantees coverage of all 12 (dim0_super x Zipf tier) cells AND all 12 base dimension values
       (4 dim0_super + 4 dim1_qty + 4 dim2_tx).
    2) Fills remaining slots evenly across high/mid/low tiers (8 high, 8 mid, 8 low for archive_size=24).
    """
    rng = np.random.default_rng(seed)
    supers = sorted({s.dim0_super for s in seen_states})
    qtys = sorted({s.dim1_qty for s in seen_states})
    txs = sorted({s.dim2_tx for s in seen_states})
    tiers = ("high", "mid", "low")

    chosen: List[MeaningState] = []
    chosen_ids = set()

    # Step 1: 12 anchors covering every (dim0_super x tier) cell, preferring uncovered qty/tx values
    for sup in supers:
        for t in tiers:
            cands = [s for s in seen_states if s.dim0_super == sup and s.zipf_tier == t and s.meaning_id not in chosen_ids]
            rng.shuffle(cands)
            cov_q = {s.dim1_qty for s in chosen}
            cov_tx = {s.dim2_tx for s in chosen}
            cands.sort(key=lambda s: (int(s.dim1_qty in cov_q) + int(s.dim2_tx in cov_tx)))
            if cands:
                chosen.append(cands[0])
                chosen_ids.add(cands[0].meaning_id)

    # Step 2: Explicitly ensure any still-missing qty or tx value is covered
    for q in qtys:
        if q not in {s.dim1_qty for s in chosen}:
            cands = [s for s in seen_states if s.dim1_qty == q and s.meaning_id not in chosen_ids]
            if cands:
                pick = cands[int(rng.integers(0, len(cands)))]
                chosen.append(pick)
                chosen_ids.add(pick.meaning_id)
    for tx in txs:
        if tx not in {s.dim2_tx for s in chosen}:
            cands = [s for s in seen_states if s.dim2_tx == tx and s.meaning_id not in chosen_ids]
            if cands:
                pick = cands[int(rng.integers(0, len(cands)))]
                chosen.append(pick)
                chosen_ids.add(pick.meaning_id)

    # Step 3: Fill remaining slots evenly round-robin across high / mid / low tiers
    tier_pools = {t: [s for s in seen_states if s.zipf_tier == t and s.meaning_id not in chosen_ids] for t in tiers}
    for t in tiers:
        rng.shuffle(tier_pools[t])
    while len(chosen) < archive_size:
        progressed = False
        # Pick tier with fewest chosen so far
        counts = {t: sum(1 for s in chosen if s.zipf_tier == t) for t in tiers}
        for t in sorted(tiers, key=lambda x: counts[x]):
            if tier_pools[t] and len(chosen) < archive_size:
                pick = tier_pools[t].pop()
                chosen.append(pick)
                chosen_ids.add(pick.meaning_id)
                progressed = True
                break
        if not progressed:
            break

    return chosen[:archive_size]


def world_summary_sha256(states: Sequence[MeaningState]) -> str:
    payload = "|".join(f"{s.meaning_id}:{s.dim0_super}:{int(s.is_holdout)}:{s.zipf_tier}" for s in states)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
