#!/usr/bin/env python3
"""
Route 2 v15 — Pure-Visual Clay Tablet Schema & 768x768 Renderer (Pure CPU, Zero Audio/Phonetics)

Deterministic module for:
1. Rendering 1- to 3-slot pure-visual clay tablets (each slot on a 16x16 local grid)
   onto a 768x768 monochrome bitmap (stroke >= 14 px, i.e., >= 1/56 of canvas width),
   with strict per-slot clipping so strokes never bleed across gutters.
2. Representing the 4x4x4 = 64 pure-visual administrative ledger states (48 seen + 16 strict
   held-out compositional combinations, directly inheriting v1-v3 pilot state space):
   - 4 attested commodities: barley (Uruk SE), sheep (Uruk UDU), vessel (Uruk DUG), ox (Uruk GU4)
   - 4 quantity tiers: 1, 2, 5, 10 units (pure geometric tallies; Arabic/Roman digits blocked)
   - 4 invisible institutional contract relations: spot delivery, deferred credit, ritual gift, custodial deposit
3. Objective, model-free geometry & complexity metrics:
   - Pelli et al. (2006) perimetric complexity P^2 / (4 * pi * A)
   - ink_ratio, primitive_count, component_count
   - symmetric Chamfer distance on 1-pixel Zhang-Suen morphological skeletons
   - deterministic wet-clay physical erosion / smudge noise control (seeded strictly via SHA-256)
   - deterministic pixel SHA-256 hash for provenance receipts.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

LayoutType = Literal["single", "LR", "TB", "L_TB", "T_LR", "LLL"]
PrimitiveKind = Literal["line", "arc", "circle", "dot"]

GRID_MAX = 15
DEFAULT_CANVAS = 768
MIN_STROKE_RATIO = 1.0 / 56.0  # >= 14 px at 768x768


@dataclass(frozen=True)
class Primitive:
    """Single geometric stroke primitive on a 16x16 local component grid (0..15)."""

    kind: PrimitiveKind
    params: Tuple[float, ...]

    def validate(self) -> None:
        if self.kind == "line":
            if len(self.params) != 4:
                raise ValueError(f"line expects 4 params, got {self.params}")
            for v in self.params:
                if not (0 <= v <= GRID_MAX):
                    raise ValueError(f"line coord out of 0..{GRID_MAX}: {self.params}")
        elif self.kind == "circle":
            if len(self.params) != 3:
                raise ValueError(f"circle expects 3 params, got {self.params}")
            cx, cy, r = self.params
            if not (0 <= cx <= GRID_MAX and 0 <= cy <= GRID_MAX and 1.5 <= r <= 7.5):
                raise ValueError(f"circle params out of range: {self.params}")
            if not (cx - r >= -0.5 and cx + r <= GRID_MAX + 0.5 and cy - r >= -0.5 and cy + r <= GRID_MAX + 0.5):
                raise ValueError(f"circle overflows 0..{GRID_MAX}: {self.params}")
        elif self.kind == "arc":
            if len(self.params) != 5:
                raise ValueError(f"arc expects 5 params, got {self.params}")
            cx, cy, r, a0, a1 = self.params
            if not (0 <= cx <= GRID_MAX and 0 <= cy <= GRID_MAX and 1.5 <= r <= 7.5):
                raise ValueError(f"arc params out of range: {self.params}")
            if not (-360 <= a0 <= 360 and -360 <= a1 <= 360):
                raise ValueError(f"arc angles out of range: {self.params}")
            span = (a1 - a0) % 360.0
            if span < 15.0:
                raise ValueError(f"arc span must be >= 15 deg (use circle for 360 deg): {self.params}")
            for k in range(17):
                ang = math.radians(a0 + span * (k / 16.0))
                px = cx + r * math.cos(ang)
                py = cy + r * math.sin(ang)
                if not (-0.5 <= px <= GRID_MAX + 0.5 and -0.5 <= py <= GRID_MAX + 0.5):
                    raise ValueError(f"arc point ({px:.2f}, {py:.2f}) overflows 0..{GRID_MAX}: {self.params}")
        elif self.kind == "dot":
            if len(self.params) != 2:
                raise ValueError(f"dot expects 2 params, got {self.params}")
            cx, cy = self.params
            if not (0 <= cx <= GRID_MAX and 0 <= cy <= GRID_MAX):
                raise ValueError(f"dot coords out of range: {self.params}")
        else:
            raise ValueError(f"unknown primitive kind: {self.kind}")


@dataclass(frozen=True)
class Component:
    """One 16x16 visual glyph slot (e.g., commodity pictograph, quantity tally, silent visual determinative)."""

    primitives: Tuple[Primitive, ...]
    label: str = ""

    def validate(self, max_primitives: Optional[int] = None) -> None:
        if len(self.primitives) == 0:
            raise ValueError("Component must have at least 1 primitive")
        if max_primitives is not None and len(self.primitives) > max_primitives:
            raise ValueError(f"Component has {len(self.primitives)} primitives, exceeding {max_primitives}")
        for p in self.primitives:
            p.validate()


@dataclass(frozen=True)
class TabletSpec:
    """Pure-visual clay tablet specification: spatial layout + 1 to 3 visual component slots."""

    layout: LayoutType
    components: Tuple[Component, ...]
    meaning_id: str = ""

    def validate(self, max_primitives_per_component: Optional[int] = None) -> None:
        expected_n = {"single": 1, "LR": 2, "TB": 2, "L_TB": 3, "T_LR": 3, "LLL": 3}
        if self.layout not in expected_n:
            raise ValueError(f"Unsupported layout: {self.layout}")
        if len(self.components) != expected_n[self.layout]:
            raise ValueError(f"Layout {self.layout} requires {expected_n[self.layout]} components")
        for c in self.components:
            c.validate(max_primitives=max_primitives_per_component)

    def to_dict(self) -> Dict:
        return {
            "layout": self.layout,
            "meaning_id": self.meaning_id,
            "components": [
                {
                    "label": c.label,
                    "primitives": [{"kind": p.kind, "params": list(p.params)} for p in c.primitives],
                }
                for c in self.components
            ],
        }


def layout_boxes(layout: LayoutType, size: int = DEFAULT_CANVAS) -> List[Tuple[float, float, float, float]]:
    """Return pixel bounding boxes for each component slot with 9% outer margin and 5% gutter."""
    m = 0.09 * size
    g = 0.05 * size
    inner = size - 2 * m
    half = (inner - g) / 2.0
    third = (inner - 2 * g) / 3.0

    if layout == "single":
        return [(m, m, size - m, size - m)]
    if layout == "LR":
        h = min(inner, half * 1.45)
        y0 = (size - h) / 2.0
        return [(m, y0, m + half, y0 + h), (m + half + g, y0, size - m, y0 + h)]
    if layout == "TB":
        w = min(inner, half * 1.45)
        x0 = (size - w) / 2.0
        return [(x0, m, x0 + w, m + half), (x0, m + half + g, x0 + w, size - m)]
    if layout == "L_TB":
        w_left = inner * 0.36
        h_half = (inner - g) / 2.0
        return [
            (m, m + inner * 0.14, m + w_left, size - m - inner * 0.14),
            (m + w_left + g, m, size - m, m + h_half),
            (m + w_left + g, m + h_half + g, size - m, size - m),
        ]
    if layout == "T_LR":
        h_top = inner * 0.36
        w_half = (inner - g) / 2.0
        return [
            (m + inner * 0.14, m, size - m - inner * 0.14, m + h_top),
            (m, m + h_top + g, m + w_half, size - m),
            (m + w_half + g, m + h_top + g, size - m, size - m),
        ]
    if layout == "LLL":
        h = min(inner, third * 1.95)
        y0 = (size - h) / 2.0
        return [(m + i * (third + g), y0, m + i * (third + g) + third, y0 + h) for i in range(3)]
    raise ValueError(f"Unknown layout: {layout}")


def _deterministic_u01(tag: str, count: int) -> List[float]:
    """Derive reproducible floats in [0, 1] strictly from SHA-256 (zero global RNG)."""
    out = []
    block = 0
    while len(out) < count:
        digest = hashlib.sha256(f"{tag}:{block}".encode("utf-8")).digest()
        for i in range(0, 32, 8):
            out.append(int.from_bytes(digest[i : i + 8], "big") / float(2**64 - 1))
            if len(out) == count:
                break
        block += 1
    return out


def _draw_rounded_line(draw: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, width: int) -> None:
    draw.line([(x0, y0), (x1, y1)], fill=0, width=width)
    r = width / 2.0
    draw.ellipse([(x0 - r, y0 - r), (x0 + r, y0 + r)], fill=0)
    draw.ellipse([(x1 - r, y1 - r), (x1 + r, y1 + r)], fill=0)


def render_tablet(
    spec: TabletSpec,
    canvas_size: int = DEFAULT_CANVAS,
    stroke_px: int = 16,
    max_primitives_per_component: Optional[int] = None,
    jitter_seed: Optional[int] = None,
    max_jitter_deg: float = 8.0,
    max_jitter_frac: float = 0.03,
    supersample: int = 2,
) -> Image.Image:
    """Render a TabletSpec onto a 768x768 monochrome ('L') image with strict per-slot clipping."""
    spec.validate(max_primitives_per_component=max_primitives_per_component)
    min_stroke = math.ceil(canvas_size * MIN_STROKE_RATIO)
    effective_stroke = max(stroke_px, min_stroke)

    ss = max(1, int(supersample))
    hi_size = canvas_size * ss
    hi_stroke = effective_stroke * ss
    pad_clip = max(hi_stroke * 2, int(0.035 * hi_size))

    img = Image.new("L", (hi_size, hi_size), color=255)
    boxes = layout_boxes(spec.layout, size=hi_size)

    for comp, (bx0, by0, bx1, by1) in zip(spec.components, boxes):
        bw = bx1 - bx0
        bh = by1 - by0
        side = min(bw, bh)
        ox = bx0 + (bw - side) / 2.0
        oy = by0 + (bh - side) / 2.0

        cx0 = max(0, int(math.floor(bx0 - pad_clip * 0.6)))
        cy0 = max(0, int(math.floor(by0 - pad_clip * 0.6)))
        cx1 = min(hi_size, int(math.ceil(bx1 + pad_clip * 0.6)))
        cy1 = min(hi_size, int(math.ceil(by1 + pad_clip * 0.6)))
        slot_img = Image.new("L", (cx1 - cx0, cy1 - cy0), color=255)
        draw = ImageDraw.Draw(slot_img)

        def map_pt(gx: float, gy: float) -> Tuple[float, float]:
            return (
                ox + (gx / float(GRID_MAX)) * side - cx0,
                oy + (gy / float(GRID_MAX)) * side - cy0,
            )

        for prim in comp.primitives:
            if prim.kind == "line":
                x0, y0 = map_pt(prim.params[0], prim.params[1])
                x1, y1 = map_pt(prim.params[2], prim.params[3])
                _draw_rounded_line(draw, x0, y0, x1, y1, width=hi_stroke)
            elif prim.kind == "circle":
                cx, cy = map_pt(prim.params[0], prim.params[1])
                rad = (prim.params[2] / float(GRID_MAX)) * side
                draw.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], outline=0, width=hi_stroke)
            elif prim.kind == "arc":
                cx, cy = map_pt(prim.params[0], prim.params[1])
                rad = (prim.params[2] / float(GRID_MAX)) * side
                a0, a1 = prim.params[3], prim.params[4]
                draw.arc([(cx - rad, cy - rad), (cx + rad, cy + rad)], start=a0, end=a1, fill=0, width=hi_stroke)
            elif prim.kind == "dot":
                cx, cy = map_pt(prim.params[0], prim.params[1])
                rad = min(pad_clip * 0.52, max(hi_stroke * 0.72, (0.45 / float(GRID_MAX)) * side))
                draw.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], fill=0)

        patch = np.minimum(
            np.asarray(img.crop((cx0, cy0, cx1, cy1)), dtype=np.uint8),
            np.asarray(slot_img, dtype=np.uint8),
        )
        img.paste(Image.fromarray(patch), (cx0, cy0))

    if jitter_seed is not None:
        u0, u1, u2 = _deterministic_u01(f"route2-v15-jitter:{jitter_seed}", 3)
        deg = (2.0 * u0 - 1.0) * max_jitter_deg
        dx = (2.0 * u1 - 1.0) * max_jitter_frac * hi_size
        dy = (2.0 * u2 - 1.0) * max_jitter_frac * hi_size
        img = img.rotate(deg, resample=Image.Resampling.BICUBIC, fillcolor=255)
        img = img.transform(
            img.size,
            Image.Transform.AFFINE,
            (1.0, 0.0, -dx, 0.0, 1.0, -dy),
            resample=Image.Resampling.BICUBIC,
            fillcolor=255,
        )

    if ss > 1:
        img = img.resize((canvas_size, canvas_size), resample=Image.Resampling.LANCZOS)
    return img


def apply_wet_clay_erosion(img: Image.Image, severity: float, seed: int) -> Image.Image:
    """Deterministic physical clay-smudge / erosion noise control (calibrated out-of-fold to match error rate).

    severity in [0.0, 1.0] smoothly spans mild clay wear (0.2) to heavy stroke-breaking erosion & washout (0.95+)
    so out-of-fold calibration can match high false-friend mismatch rates (up to >90%).
    """
    sev = max(0.0, min(1.0, float(severity)))
    if sev == 0.0:
        return img.copy()
    w, h = img.size
    out = img.filter(ImageFilter.GaussianBlur(radius=1.0 + 7.5 * sev))
    # Progressive low-contrast clay washout at high severity
    arr = np.asarray(out, dtype=np.float32)
    wash = 0.72 * (sev ** 1.6)
    arr = arr + (255.0 - arr) * wash
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(out)
    n_chips = max(3, int(round(6 + 34 * sev)))
    us = _deterministic_u01(f"route2-v15-erosion:{seed}:{sev:.3f}", n_chips * 3)
    for i in range(n_chips):
        cx = (0.08 + 0.84 * us[3 * i]) * w
        cy = (0.08 + 0.84 * us[3 * i + 1]) * h
        rad = (0.025 + 0.095 * sev * (0.5 + us[3 * i + 2])) * w
        draw.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], fill=255)
    return out


def stroke_cost(spec: TabletSpec) -> Dict[str, float]:
    """Deterministic physical stroke cost C(G) = N_prim + 0.15 * L_norm.

    Each primitive's length is normalized to its component's [0, 1] x [0, 1] local slot:
    - line: Euclidean length / 15.0
    - circle: 2 * pi * r / 15.0
    - arc: (span_rad * r) / 15.0
    - dot: fixed stylus press cost 0.05
    """
    n_prim = 0
    l_norm = 0.0
    for comp in spec.components:
        for p in comp.primitives:
            n_prim += 1
            if p.kind == "line":
                x0, y0, x1, y1 = p.params
                l_norm += math.hypot(x1 - x0, y1 - y0) / float(GRID_MAX)
            elif p.kind == "circle":
                l_norm += (2.0 * math.pi * p.params[2]) / float(GRID_MAX)
            elif p.kind == "arc":
                span_deg = (p.params[4] - p.params[3]) % 360.0
                l_norm += (math.radians(span_deg) * p.params[2]) / float(GRID_MAX)
            elif p.kind == "dot":
                l_norm += 0.05
    cost = float(n_prim) + 0.15 * l_norm
    return {"n_prim": n_prim, "l_norm": round(l_norm, 4), "stroke_cost": round(cost, 4)}


def image_sha256(img: Image.Image) -> str:
    arr = np.asarray(img.convert("L"), dtype=np.uint8)
    h = hashlib.sha256()
    h.update(f"{arr.shape[0]}x{arr.shape[1]}:".encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def perimetric_complexity(img: Image.Image, threshold: int = 128) -> float:
    """Pelli et al. (2006) perimetric complexity: P^2 / (4 * pi * A)."""
    arr = np.asarray(img.convert("L"), dtype=np.uint8)
    fg = arr < threshold
    area = int(fg.sum())
    if area == 0:
        return 0.0
    padded = np.pad(fg, 1, mode="constant", constant_values=False)
    edges_h = np.logical_xor(padded[:, 1:], padded[:, :-1]).sum()
    edges_v = np.logical_xor(padded[1:, :], padded[:-1, :]).sum()
    perim = float(edges_h + edges_v)
    return float((perim * perim) / (4.0 * math.pi * float(area)))


def _skeletonize_binary(fg: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning to 1-pixel morphological skeleton (pure numpy, deterministic)."""
    img = fg.astype(np.uint8).copy()
    if img.sum() == 0:
        return fg
    while True:
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1, mode="constant", constant_values=0)
            p2, p3, p4 = p[0:-2, 1:-1], p[0:-2, 2:], p[1:-1, 2:]
            p5, p6, p7 = p[2:, 2:], p[2:, 1:-1], p[2:, 0:-2]
            p8, p9 = p[1:-1, 0:-2], p[0:-2, 0:-2]
            nbrs = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            cond1 = (img == 1) & (nbrs >= 2) & (nbrs <= 6) & (transitions == 1)
            cond2 = (
                (((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0))
                if step == 0
                else (((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0))
            )
            remove = cond1 & cond2
            if remove.any():
                img[remove] = 0
                changed = True
        if not changed:
            break
    return img.astype(bool)


def chamfer_distance(
    img_a: Image.Image,
    img_b: Image.Image,
    grid: int = 64,
    threshold: int = 128,
    skeletonize: bool = True,
) -> float:
    """Symmetric normalized Chamfer distance in [0, sqrt(2)] on a 1-pixel binary skeleton grid."""
    a = np.asarray(img_a.convert("L").resize((grid, grid), Image.Resampling.BILINEAR)) < threshold
    b = np.asarray(img_b.convert("L").resize((grid, grid), Image.Resampling.BILINEAR)) < threshold
    if skeletonize:
        a = _skeletonize_binary(a)
        b = _skeletonize_binary(b)
    pts_a = np.argwhere(a).astype(np.float32) / float(grid)
    pts_b = np.argwhere(b).astype(np.float32) / float(grid)
    if len(pts_a) == 0 and len(pts_b) == 0:
        return 0.0
    if len(pts_a) == 0 or len(pts_b) == 0:
        return math.sqrt(2.0)
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    d2 = (diff * diff).sum(axis=-1)
    return float(0.5 * (np.sqrt(d2.min(axis=1)).mean() + np.sqrt(d2.min(axis=0)).mean()))


def tablet_metrics(img: Image.Image, spec: Optional[TabletSpec] = None) -> Dict:
    arr = np.asarray(img.convert("L"), dtype=np.uint8)
    fg = arr < 128
    out = {
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "ink_ratio": round(float(fg.mean()), 5),
        "perimetric_complexity": round(perimetric_complexity(img), 3),
        "pixel_sha256": image_sha256(img),
    }
    if spec is not None:
        out["layout"] = spec.layout
        out["component_count"] = len(spec.components)
        out["primitive_count"] = sum(len(c.primitives) for c in spec.components)
        sc = stroke_cost(spec)
        out["l_norm"] = sc["l_norm"]
        out["stroke_cost"] = sc["stroke_cost"]
    return out


# ---------------------------------------------------------------------------
# Pure-visual schematic prototypes for the 4x4x4 = 64 ledger space
# (Commodities + Geometric Tallies + Silent Visual Category Determinatives +
#  Compressed Homographic False-Friend schematic pair; strictly schematic.)
# ---------------------------------------------------------------------------
PROTOTYPE_GLYPHS: Dict[str, Component] = {
    # 4 Attested Commodities (Uruk SE, UDU, DUG, GU4)
    "barley": Component(
        label="barley",
        primitives=(
            Primitive("line", (8, 14, 8, 2)),
            Primitive("line", (8, 11, 4, 8)),
            Primitive("line", (8, 11, 12, 8)),
            Primitive("line", (8, 7, 4, 4)),
            Primitive("line", (8, 7, 12, 4)),
            Primitive("dot", (8, 1)),
        ),
    ),
    "sheep": Component(
        label="sheep",
        primitives=(
            Primitive("circle", (8, 8, 6)),
            Primitive("line", (3, 8, 13, 8)),
            Primitive("line", (8, 3, 8, 13)),
        ),
    ),
    "vessel": Component(
        label="vessel",
        primitives=(
            Primitive("circle", (8, 10, 4)),
            Primitive("line", (6, 6, 6, 3)),
            Primitive("line", (10, 6, 10, 3)),
            Primitive("line", (4, 3, 12, 3)),
            Primitive("line", (5, 14, 11, 14)),
        ),
    ),
    "ox": Component(
        label="ox",
        primitives=(
            Primitive("line", (4, 7, 12, 7)),
            Primitive("line", (4, 7, 8, 14)),
            Primitive("line", (12, 7, 8, 14)),
            Primitive("arc", (8, 2.5, 4.5, 15, 165)),
        ),
    ),
    # Geometric Tally Marks (blocking Arabic/Roman numerals)
    "tally_two": Component(
        label="tally_two",
        primitives=(
            Primitive("dot", (5, 8)),
            Primitive("dot", (11, 8)),
        ),
    ),
    "tally_five": Component(
        label="tally_five",
        primitives=(
            Primitive("circle", (8, 8, 5)),
            Primitive("dot", (8, 8)),
        ),
    ),
    # Silent Visual Semantic Determinatives (zero audio / zero letters)
    "det_credit": Component(
        label="det_credit",
        primitives=(
            Primitive("line", (3, 6, 13, 6)),
            Primitive("line", (8, 6, 8, 13)),
            Primitive("line", (5, 13, 11, 13)),
        ),
    ),
    "det_deposit": Component(
        label="det_deposit",
        primitives=(
            Primitive("line", (3, 4, 13, 4)),
            Primitive("line", (3, 12, 13, 12)),
            Primitive("line", (3, 4, 3, 12)),
            Primitive("line", (13, 4, 13, 12)),
        ),
    ),
    # Compressed Gen-12 Homographic False-Friend pair (minimal strokes, tiny Chamfer gap)
    "compressed_commA_credit": Component(
        label="compressed_commA_credit",
        primitives=(
            Primitive("line", (3, 13, 13, 3)),
            Primitive("line", (3, 6, 12, 12)),
            Primitive("dot", (8, 2)),
        ),
    ),
    "compressed_commB_gift": Component(
        label="compressed_commB_gift",
        primitives=(
            Primitive("line", (3, 12.6, 13, 3.2)),
            Primitive("line", (3.2, 6.2, 12.2, 12)),
            Primitive("dot", (8.2, 2.2)),
        ),
    ),
}


def run_self_check() -> Dict:
    """Pure-CPU verification of pure-visual rendering, slot clipping, erosion noise, and skeleton Chamfer."""
    commodities = ["barley", "sheep", "vessel", "ox"]
    imgs = {}
    metrics = {}
    for name in commodities:
        spec = TabletSpec("single", (PROTOTYPE_GLYPHS[name],), meaning_id=name)
        im = render_tablet(spec)
        imgs[name] = im
        metrics[name] = tablet_metrics(im, spec)

    # Compositional 3-slot visual ledger: silent visual determinative + commodity + geometric tally
    comp3_spec = TabletSpec(
        "L_TB",
        (PROTOTYPE_GLYPHS["det_credit"], PROTOTYPE_GLYPHS["barley"], PROTOTYPE_GLYPHS["tally_five"]),
        meaning_id="barley_5_deferred_credit",
    )
    comp3_im = render_tablet(comp3_spec)

    # Compressed homographic false-friend pair + wet-clay erosion noise control
    ff_a_spec = TabletSpec("single", (PROTOTYPE_GLYPHS["compressed_commA_credit"],), meaning_id="commA_credit")
    ff_b_spec = TabletSpec("single", (PROTOTYPE_GLYPHS["compressed_commB_gift"],), meaning_id="commB_gift")
    ff_a_im = render_tablet(ff_a_spec)
    ff_b_im = render_tablet(ff_b_spec)
    noise_im = apply_wet_clay_erosion(ff_a_im, severity=0.45, seed=2027)

    dists = []
    min_pair = None
    for i in range(len(commodities)):
        for j in range(i + 1, len(commodities)):
            d = chamfer_distance(imgs[commodities[i]], imgs[commodities[j]], skeletonize=True)
            dists.append(d)
            if min_pair is None or d < min_pair[0]:
                min_pair = (d, commodities[i], commodities[j])

    ff_dist = chamfer_distance(ff_a_im, ff_b_im, skeletonize=True)
    return {
        "canvas_size": DEFAULT_CANVAS,
        "min_stroke_px": math.ceil(DEFAULT_CANVAS * MIN_STROKE_RATIO),
        "chamfer_mode": "zhang_suen_skeleton_64x64",
        "commodities": metrics,
        "compositional_3slot_visual": tablet_metrics(comp3_im, comp3_spec),
        "homographic_ff_A": tablet_metrics(ff_a_im, ff_a_spec),
        "homographic_ff_B": tablet_metrics(ff_b_im, ff_b_spec),
        "wet_clay_noise_control": tablet_metrics(noise_im, None),
        "commodity_chamfer_min": round(min_pair[0], 4),
        "commodity_chamfer_min_pair": [min_pair[1], min_pair[2]],
        "commodity_chamfer_mean": round(float(np.mean(dists)), 4),
        "false_friend_chamfer": round(ff_dist, 4),
        "false_friend_closer_than_min_commodity": bool(ff_dist < min_pair[0]),
    }


if __name__ == "__main__":
    print(json.dumps(run_self_check(), ensure_ascii=False, indent=2))
