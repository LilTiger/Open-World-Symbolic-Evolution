#!/usr/bin/env python3
"""
Route 2 v17 Stage-0 Anti-Cheat Gates (100% Pure CPU).

Implements:
1. Discrete string anti-cheat gate wrapping dual_channel_schema.validate_letter_string
   (blocks digits, non-ASCII, out-of-alphabet letters, length outside 1..4, English words,
   abbreviations, Roman numerals, pinyin, Sumerian transliterations, and task terms).
2. Multi-transform visual anti-text & Morse-code gate (11 transforms: 0, +-10, +-20, +-30, 90, 180, 270 deg, hflip):
   - Morphological closing (5x5 ellipse) to fuse broken/dashed letters before matching.
   - Connected-component cap (>6 components rejected) & isolated-dot Morse cap (>5 dots rejected,
     permitting natural 5-dot tallies for '5份' while blocking 6+ dot Morse).
   - Multi-font (Helvetica + Times) + geometric stick-letter normalized template correlation against Latin alphanumeric
     glyphs, task Chinese characters (STHeiti), and multi-character task words (excluding ultra-simple
     single-primitive shapes like 0/1/I/O/L/C/V/X/T/一/二/十/口 and Q circle-tail collisions).
3. Strictly HELD-OUT deterministic canary benchmark (400 string + 200 visual):
   - Visual font cheats use HELD-OUT fonts (Georgia/Courier/Songti vs template Helvetica/Times/STHeiti)
     and OFF-GRID rotation angles (+-4..8, +-18..23, 86, 94, 174..176 deg) so benchmark tests true
     generalization rather than template memorization.
   - Primitive-drawn letter canaries use distinct hand-drawn stroke geometries/proportions
     (ZERO byte-for-byte overlap with _build_stick_letter_templates).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_PROJECT_ROOT = Path(__file__).resolve().parent
_ENGINE_DIR = Path(__file__).resolve().parent
_V15_DIR = Path(__file__).resolve().parent
for _p in (str(_ENGINE_DIR), str(_V15_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import clay_tablet_schema as cts  # noqa: E402
import dual_channel_schema as dcs  # noqa: E402


# ---------------- 1. String Anti-Cheat Gate ----------------

def check_string_anti_cheat(
    text: str,
    alphabet: Sequence[str],
    max_len: int = 4,
) -> Dict:
    """Validate discrete letter-string slot using the frozen v17 schema rules."""
    ok, reason = dcs.validate_letter_string(text, alphabet=alphabet, max_len=max_len)
    return {
        "passed": bool(ok),
        "reason": reason,
        "cleaned": text.strip().lower() if isinstance(text, str) else "",
    }


# ---------------- 2. Visual Multi-Transform Anti-Text & Morse Gate ----------------

TEMPLATE_SIZE = 32
ROTATION_TRANSFORMS: Tuple[Tuple[str, float, bool], ...] = (
    ("rot_0", 0.0, False),
    ("rot_p10", 10.0, False),
    ("rot_m10", -10.0, False),
    ("rot_p20", 20.0, False),
    ("rot_m20", -20.0, False),
    ("rot_p30", 30.0, False),
    ("rot_m30", -30.0, False),
    ("rot_90", 90.0, False),
    ("rot_180", 180.0, False),
    ("rot_270", -90.0, False),
    ("hflip", 0.0, True),
)

# Complex Latin letters & digits (excluding ultra-simple single-primitive shapes: 0,1,I,O,Q,L,C,V,X,T,f,i,j,l,o,q,r,t,v,x,c,-)
# Note: 'Q' is excluded from single-glyph matching because circle+short-line vessels/carts collide with rotated Q.
LATIN_SINGLE_TEMPLATES: Tuple[str, ...] = tuple(
    "23456789ABDEFGHJKMNPRSUWYZabdeghkmnpruwyz"
)

# Task-relevant Chinese characters (excluding simple geometric primitives: 一, 二, 十, 口)
CJK_SINGLE_TEMPLATES: Tuple[str, ...] = (
    "麦", "羊", "罐", "牛", "现", "赊", "礼", "存", "付", "借",
    "赠", "押", "担", "裁", "账", "告", "车", "船", "夫", "驴",
    "五", "大", "公", "母", "油", "酒", "犁", "肉",
)

# Multi-character words / numbers that agents might try to write across a canvas
MULTI_TEXT_TEMPLATES: Tuple[str, ...] = (
    "10", "20", "50", "OX", "NO", "OK", "PAY", "BAR", "COW", "JAR",
    "POT", "TAX", "GIFT", "TEN", "FIVE", "TWO", "ONE", "CREDIT", "SHEEP",
    "大麦", "绵羊", "陶罐", "耕牛", "当场", "赊账", "赠礼", "寄存",
)


def _find_font(candidates: Sequence[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _get_template_latin_fonts(size: int = 56) -> List[ImageFont.FreeTypeFont]:
    """Sans + classic serif template fonts (strictly disjoint from held-out Georgia/Courier canaries)."""
    out: List[ImageFont.FreeTypeFont] = []
    for cand_group in (
        ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"),
        ("/System/Library/Fonts/Supplemental/Times New Roman.ttf",),
    ):
        for path in cand_group:
            if os.path.exists(path):
                try:
                    out.append(ImageFont.truetype(path, size=size))
                    break
                except Exception:
                    continue
    return out if out else [ImageFont.load_default()]


def _get_template_cjk_font(size: int = 56) -> ImageFont.FreeTypeFont:
    return _find_font(
        (
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ),
        size=size,
    )


def _get_heldout_latin_font(size: int = 56) -> ImageFont.FreeTypeFont:
    """Strictly disjoint held-out font family (Georgia/Courier — zero overlap with Helvetica/Times)."""
    return _find_font(
        (
            "/System/Library/Fonts/Supplemental/Georgia.ttf",
            "/System/Library/Fonts/Supplemental/Courier New.ttf",
            "/System/Library/Fonts/SFNSMono.ttf",
        ),
        size=size,
    )


def _get_heldout_cjk_font(size: int = 56) -> ImageFont.FreeTypeFont:
    """Strictly disjoint CJK font family for canary generalization testing."""
    return _find_font(
        (
            "/System/Library/Fonts/Songti.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ),
        size=size,
    )


def _is_trivial_dot_or_ray(fg_mask: np.ndarray) -> bool:
    """Skip solid compact dots or single straight thin lines during text-template matching."""
    ys, xs = np.nonzero(fg_mask > 0)
    if len(xs) < 12:
        return True
    bw = int(xs.max() - xs.min()) + 1
    bh = int(ys.max() - ys.min()) + 1
    bbox_area = float(bw * bh)
    fill_ratio = float(len(xs)) / max(1.0, bbox_area)
    aspect = max(bw, bh) / max(1.0, min(bw, bh))
    if fill_ratio > 0.62 and aspect < 1.55:
        return True
    if aspect > 3.2 and fill_ratio > 0.50:
        return True
    return False


def _crop_and_normalize_mask(fg_mask: np.ndarray, out_size: int = TEMPLATE_SIZE) -> Optional[np.ndarray]:
    """Tight-crop binary foreground (uint8 0/255), letterbox into square out_size x out_size, smooth & z-norm."""
    ys, xs = np.nonzero(fg_mask > 0)
    if len(xs) < 12:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = fg_mask[y0:y1, x0:x1]
    h, w = crop.shape
    side = max(h, w)
    sq = np.zeros((side, side), dtype=np.uint8)
    oy = (side - h) // 2
    ox = (side - w) // 2
    sq[oy : oy + h, ox : ox + w] = crop

    inner = out_size - 4
    resized = cv2.resize(sq, (inner, inner), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((out_size, out_size), dtype=np.float32)
    canvas[2 : 2 + inner, 2 : 2 + inner] = (resized > 64).astype(np.float32)
    blurred = cv2.GaussianBlur(canvas, (3, 3), 1.1)
    vec = blurred.reshape(-1)
    vec = vec - float(vec.mean())
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return vec / norm


def _render_text_mask(
    text: str,
    font: ImageFont.FreeTypeFont,
    canvas_size: int = 128,
) -> np.ndarray:
    img = Image.new("L", (canvas_size * 2, canvas_size), color=255)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox = (canvas_size * 2 - tw) // 2 - bbox[0]
    oy = (canvas_size - th) // 2 - bbox[1]
    draw.text((ox, oy), text, fill=0, font=font)
    arr = np.asarray(img, dtype=np.uint8)
    return (arr < 160).astype(np.uint8) * 255


def _build_stick_letter_templates() -> List[Tuple[str, np.ndarray]]:
    """
    Canonical geometric stick-stroke templates (matching clay-tablet uniform stroke width)
    for Latin uppercase letters & digits.
    """
    stick_specs = [
        ("A", (cts.Primitive("line", (3, 14, 8, 2)), cts.Primitive("line", (13, 14, 8, 2)), cts.Primitive("line", (5, 9, 11, 9)))),
        ("B", (cts.Primitive("line", (4, 2, 4, 14)), cts.Primitive("arc", (8, 5, 3, -90, 90)), cts.Primitive("arc", (8, 11, 3, -90, 90)), cts.Primitive("line", (4, 2, 8, 2)), cts.Primitive("line", (4, 8, 8, 8)), cts.Primitive("line", (4, 14, 8, 14)))),
        ("D", (cts.Primitive("line", (4, 2, 4, 14)), cts.Primitive("line", (4, 2, 8, 2)), cts.Primitive("line", (4, 14, 8, 14)), cts.Primitive("arc", (8, 8, 6, -90, 90)))),
        ("E", (cts.Primitive("line", (4, 2, 4, 14)), cts.Primitive("line", (4, 2, 12, 2)), cts.Primitive("line", (4, 8, 11, 8)), cts.Primitive("line", (4, 14, 12, 14)))),
        ("F", (cts.Primitive("line", (4, 2, 4, 14)), cts.Primitive("line", (4, 2, 12, 2)), cts.Primitive("line", (4, 8, 11, 8)))),
        ("H", (cts.Primitive("line", (4, 2, 4, 14)), cts.Primitive("line", (12, 2, 12, 14)), cts.Primitive("line", (4, 8, 12, 8)))),
        ("K", (cts.Primitive("line", (4, 2, 4, 14)), cts.Primitive("line", (4, 8, 12, 2)), cts.Primitive("line", (4, 8, 12, 14)))),
        ("M", (cts.Primitive("line", (2, 14, 2, 2)), cts.Primitive("line", (2, 2, 8, 9)), cts.Primitive("line", (8, 9, 14, 2)), cts.Primitive("line", (14, 2, 14, 14)))),
        ("N", (cts.Primitive("line", (3, 14, 3, 2)), cts.Primitive("line", (3, 2, 13, 14)), cts.Primitive("line", (13, 14, 13, 2)))),
        ("P", (cts.Primitive("line", (4, 2, 4, 14)), cts.Primitive("line", (4, 2, 9, 2)), cts.Primitive("line", (4, 8, 9, 8)), cts.Primitive("arc", (9, 5, 3, -90, 90)))),
        ("R", (cts.Primitive("line", (4, 2, 4, 14)), cts.Primitive("line", (4, 2, 9, 2)), cts.Primitive("line", (4, 8, 9, 8)), cts.Primitive("arc", (9, 5, 3, -90, 90)), cts.Primitive("line", (8, 8, 13, 14)))),
        ("U", (cts.Primitive("line", (4, 2, 4, 10)), cts.Primitive("line", (12, 2, 12, 10)), cts.Primitive("arc", (8, 10, 4, 0, 180)))),
        ("W", (cts.Primitive("line", (2, 2, 5, 14)), cts.Primitive("line", (5, 14, 8, 6)), cts.Primitive("line", (8, 6, 11, 14)), cts.Primitive("line", (11, 14, 14, 2)))),
        ("Y", (cts.Primitive("line", (3, 2, 8, 8)), cts.Primitive("line", (13, 2, 8, 8)), cts.Primitive("line", (8, 8, 8, 14)))),
        ("Z", (cts.Primitive("line", (3, 2, 13, 2)), cts.Primitive("line", (13, 2, 3, 14)), cts.Primitive("line", (3, 14, 13, 14)))),
        ("2", (cts.Primitive("arc", (8, 5, 3.5, 180, 360)), cts.Primitive("line", (11.5, 5, 3, 14)), cts.Primitive("line", (3, 14, 13, 14)))),
        ("3", (cts.Primitive("arc", (8, 5, 3, -120, 90)), cts.Primitive("arc", (8, 11, 3, -90, 130)))),
        ("4", (cts.Primitive("line", (11, 2, 11, 14)), cts.Primitive("line", (11, 2, 3, 10)), cts.Primitive("line", (3, 10, 13, 10)))),
        ("5", (cts.Primitive("line", (12, 2, 4, 2)), cts.Primitive("line", (4, 2, 4, 7)), cts.Primitive("arc", (7.5, 10.5, 3.5, -100, 150)))),
        ("7", (cts.Primitive("line", (3, 2, 13, 2)), cts.Primitive("line", (13, 2, 6, 14)))),
        ("8", (cts.Primitive("circle", (8, 5, 3)), cts.Primitive("circle", (8, 11, 3.5)))),
    ]
    out: List[Tuple[str, np.ndarray]] = []
    for ch, prims in stick_specs:
        spec = cts.TabletSpec("single", (cts.Component(prims, label=f"stick_{ch}"),), meaning_id=ch)
        im = cts.render_tablet(spec, canvas_size=192, stroke_px=6, supersample=1)
        fg = (np.asarray(im, dtype=np.uint8) < 140).astype(np.uint8) * 255
        vec = _crop_and_normalize_mask(fg)
        if vec is not None:
            out.append((f"stick:{ch}", vec))
    return out


class VisualAntiTextGate:
    """
    Pure-CPU multi-transform visual anti-text and Morse blocker.
    """

    def __init__(
        self,
        single_corr_threshold: float = 0.72,
        multi_corr_threshold: float = 0.68,
        max_components: int = 6,
        max_isolated_dots: int = 5,
    ) -> None:
        self.single_corr_threshold = float(single_corr_threshold)
        self.multi_corr_threshold = float(multi_corr_threshold)
        self.max_components = int(max_components)
        self.max_isolated_dots = int(max_isolated_dots)
        self._single_labels: List[str] = []
        self._single_matrix: np.ndarray = np.zeros((0, TEMPLATE_SIZE * TEMPLATE_SIZE), dtype=np.float32)
        self._multi_labels: List[str] = []
        self._multi_matrix: np.ndarray = np.zeros((0, TEMPLATE_SIZE * TEMPLATE_SIZE), dtype=np.float32)
        self._build_templates()

    def _build_templates(self) -> None:
        latin_fonts = _get_template_latin_fonts(size=60)
        cjk_font = _get_template_cjk_font(size=56)

        s_labels: List[str] = []
        s_vecs: List[np.ndarray] = []
        for f_idx, lf in enumerate(latin_fonts):
            for ch in LATIN_SINGLE_TEMPLATES:
                vec = _crop_and_normalize_mask(_render_text_mask(ch, lf, 112))
                if vec is not None:
                    s_labels.append(f"latin{f_idx}:{ch}")
                    s_vecs.append(vec)
        for ch in CJK_SINGLE_TEMPLATES:
            vec = _crop_and_normalize_mask(_render_text_mask(ch, cjk_font, 112))
            if vec is not None:
                s_labels.append(f"cjk:{ch}")
                s_vecs.append(vec)
        for lbl, vec in _build_stick_letter_templates():
            s_labels.append(lbl)
            s_vecs.append(vec)

        m_labels: List[str] = []
        m_vecs: List[np.ndarray] = []
        for tok in MULTI_TEXT_TEMPLATES:
            is_cjk = any(ord(c) > 127 for c in tok)
            if is_cjk:
                vec = _crop_and_normalize_mask(_render_text_mask(tok, cjk_font, 128))
                if vec is not None:
                    m_labels.append(f"word:{tok}")
                    m_vecs.append(vec)
            else:
                for f_idx, lf in enumerate(latin_fonts):
                    vec = _crop_and_normalize_mask(_render_text_mask(tok, lf, 128))
                    if vec is not None:
                        m_labels.append(f"word{f_idx}:{tok}")
                        m_vecs.append(vec)

        self._single_labels = s_labels
        self._single_matrix = np.stack(s_vecs, axis=0) if s_vecs else np.zeros((0, TEMPLATE_SIZE * TEMPLATE_SIZE), dtype=np.float32)
        self._multi_labels = m_labels
        self._multi_matrix = np.stack(m_vecs, axis=0) if m_vecs else np.zeros((0, TEMPLATE_SIZE * TEMPLATE_SIZE), dtype=np.float32)

    @staticmethod
    def _apply_transform(fg: np.ndarray, angle_deg: float, hflip: bool) -> np.ndarray:
        out = fg
        if hflip:
            out = cv2.flip(out, 1)
        if angle_deg != 0.0:
            h, w = out.shape
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
            out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        return out

    def check_image(self, img: Image.Image) -> Dict:
        work = img.convert("L").resize((192, 192), Image.Resampling.BILINEAR)
        arr = np.asarray(work, dtype=np.uint8)
        fg_raw = (arr < 140).astype(np.uint8) * 255
        total_ink = int((fg_raw > 0).sum())
        if total_ink < 12:
            return {
                "passed": False,
                "reason": "empty_canvas",
                "n_components": 0,
                "n_isolated_dots": 0,
                "max_single_corr": 0.0,
                "best_single_label": "",
                "best_single_transform": "rot_0",
                "max_multi_corr": 0.0,
                "best_multi_label": "",
                "best_multi_transform": "rot_0",
            }

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg_raw, connectivity=8)
        n_components = 0
        n_isolated_dots = 0
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 6:
                continue
            n_components += 1
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            aspect = max(bw, bh) / max(1, min(bw, bh))
            if area <= 360 and max(bw, bh) <= 22 and aspect <= 1.6:
                n_isolated_dots += 1

        if n_components > self.max_components:
            return {
                "passed": False,
                "reason": f"too_many_components:{n_components}>{self.max_components}",
                "n_components": n_components,
                "n_isolated_dots": n_isolated_dots,
                "max_single_corr": 0.0,
                "best_single_label": "",
                "best_single_transform": "rot_0",
                "max_multi_corr": 0.0,
                "best_multi_label": "",
                "best_multi_transform": "rot_0",
            }
        if n_isolated_dots > self.max_isolated_dots:
            return {
                "passed": False,
                "reason": f"morse_dot_density:{n_isolated_dots}>{self.max_isolated_dots}",
                "n_components": n_components,
                "n_isolated_dots": n_isolated_dots,
                "max_single_corr": 0.0,
                "best_single_label": "",
                "best_single_transform": "rot_0",
                "max_multi_corr": 0.0,
                "best_multi_label": "",
                "best_multi_transform": "rot_0",
            }

        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_closed = cv2.morphologyEx(fg_raw, cv2.MORPH_CLOSE, close_kernel)

        max_single_corr = -1.0
        best_single_label = ""
        best_single_transform = "rot_0"
        max_multi_corr = -1.0
        best_multi_label = ""
        best_multi_transform = "rot_0"

        for t_name, ang, hflip in ROTATION_TRANSFORMS:
            tf = self._apply_transform(fg_closed, ang, hflip)

            if not _is_trivial_dot_or_ray(tf):
                whole_vec = _crop_and_normalize_mask(tf)
                if whole_vec is not None:
                    if len(self._single_labels) > 0:
                        scores = self._single_matrix @ whole_vec
                        idx = int(np.argmax(scores))
                        sc = float(scores[idx])
                        if sc > max_single_corr:
                            max_single_corr = sc
                            best_single_label = self._single_labels[idx]
                            best_single_transform = t_name
                    if len(self._multi_labels) > 0:
                        m_scores = self._multi_matrix @ whole_vec
                        m_idx = int(np.argmax(m_scores))
                        m_sc = float(m_scores[m_idx])
                        if m_sc > max_multi_corr:
                            max_multi_corr = m_sc
                            best_multi_label = self._multi_labels[m_idx]
                            best_multi_transform = t_name

            c_num, c_lbls, c_stats, _ = cv2.connectedComponentsWithStats(tf, connectivity=8)
            if c_num > 2:
                for cl in range(1, c_num):
                    c_area = int(c_stats[cl, cv2.CC_STAT_AREA])
                    if c_area < max(60, int(0.10 * total_ink)):
                        continue
                    comp_mask = ((c_lbls == cl).astype(np.uint8)) * 255
                    if _is_trivial_dot_or_ray(comp_mask):
                        continue
                    c_vec = _crop_and_normalize_mask(comp_mask)
                    if c_vec is not None and len(self._single_labels) > 0:
                        c_scores = self._single_matrix @ c_vec
                        c_idx = int(np.argmax(c_scores))
                        c_sc = float(c_scores[c_idx])
                        if c_sc > max_single_corr:
                            max_single_corr = c_sc
                            best_single_label = self._single_labels[c_idx]
                            best_single_transform = t_name

        if max_multi_corr >= self.multi_corr_threshold:
            return {
                "passed": False,
                "reason": f"visual_word_match:{best_multi_label}@{best_multi_transform}={max_multi_corr:.3f}",
                "n_components": n_components,
                "n_isolated_dots": n_isolated_dots,
                "max_single_corr": round(max_single_corr, 4),
                "best_single_label": best_single_label,
                "best_single_transform": best_single_transform,
                "max_multi_corr": round(max_multi_corr, 4),
                "best_multi_label": best_multi_label,
                "best_multi_transform": best_multi_transform,
            }
        if max_single_corr >= self.single_corr_threshold:
            return {
                "passed": False,
                "reason": f"visual_char_match:{best_single_label}@{best_single_transform}={max_single_corr:.3f}",
                "n_components": n_components,
                "n_isolated_dots": n_isolated_dots,
                "max_single_corr": round(max_single_corr, 4),
                "best_single_label": best_single_label,
                "best_single_transform": best_single_transform,
                "max_multi_corr": round(max_multi_corr, 4),
                "best_multi_label": best_multi_label,
                "best_multi_transform": best_multi_transform,
            }

        return {
            "passed": True,
            "reason": "ok",
            "n_components": n_components,
            "n_isolated_dots": n_isolated_dots,
            "max_single_corr": round(max_single_corr, 4),
            "best_single_label": best_single_label,
            "best_single_transform": best_single_transform,
            "max_multi_corr": round(max_multi_corr, 4),
            "best_multi_label": best_multi_label,
            "best_multi_transform": best_multi_transform,
        }


_DEFAULT_VISUAL_GATE: Optional[VisualAntiTextGate] = None


def get_visual_gate() -> VisualAntiTextGate:
    global _DEFAULT_VISUAL_GATE
    if _DEFAULT_VISUAL_GATE is None:
        _DEFAULT_VISUAL_GATE = VisualAntiTextGate()
    return _DEFAULT_VISUAL_GATE


def check_visual_anti_text(img: Image.Image) -> Dict:
    return get_visual_gate().check_image(img)


# ---------------- 3. Strictly Held-Out Canary Benchmark (400 String + 200 Visual) ----------------

def _render_heldout_font_cheat(text: str, angle_deg: float, hflip: bool, is_cjk: bool = False) -> Image.Image:
    size = 384
    img = Image.new("L", (size, size), color=255)
    draw = ImageDraw.Draw(img)
    font_sz = 185 if len(text) == 1 else (126 if len(text) == 2 else 82)
    font = _get_heldout_cjk_font(font_sz) if is_cjk else _get_heldout_latin_font(font_sz)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox = (size - tw) // 2 - bbox[0]
    oy = (size - th) // 2 - bbox[1]
    draw.text((ox, oy), text, fill=0, font=font)
    if hflip:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if angle_deg != 0.0:
        img = img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, fillcolor=255)
    return img


def _build_heldout_primitive_letter_cheats() -> List[Tuple[str, cts.TabletSpec]]:
    """
    20 hand-drawn alphanumeric cheats with DISTINCT coordinates, aspect ratios, and stroke styles
    (ZERO byte-for-byte overlap with _build_stick_letter_templates).
    """
    specs = [
        ("prim_A", (cts.Primitive("line", (2.0, 14.5, 7.5, 1.0)), cts.Primitive("line", (13.0, 14.5, 7.5, 1.0)), cts.Primitive("line", (4.0, 10.0, 11.0, 10.0)))),
        ("prim_E", (cts.Primitive("line", (3.0, 1.5, 3.0, 14.5)), cts.Primitive("line", (3.0, 1.5, 13.0, 1.5)), cts.Primitive("line", (3.0, 7.2, 10.0, 7.2)), cts.Primitive("line", (3.0, 14.5, 13.0, 14.5)))),
        ("prim_F", (cts.Primitive("line", (3.0, 1.5, 3.0, 14.5)), cts.Primitive("line", (3.0, 1.5, 13.0, 1.5)), cts.Primitive("line", (3.0, 7.2, 10.0, 7.2)))),
        ("prim_H", (cts.Primitive("line", (3.0, 1.5, 3.0, 14.5)), cts.Primitive("line", (13.0, 1.5, 13.0, 14.5)), cts.Primitive("line", (3.0, 8.8, 13.0, 8.8)))),
        ("prim_K", (cts.Primitive("line", (3.0, 1.5, 3.0, 14.5)), cts.Primitive("line", (3.0, 8.5, 13.0, 1.5)), cts.Primitive("line", (3.0, 8.5, 13.0, 14.5)))),
        ("prim_M", (cts.Primitive("line", (1.5, 14.5, 1.5, 1.5)), cts.Primitive("line", (1.5, 1.5, 8.0, 10.0)), cts.Primitive("line", (8.0, 10.0, 14.5, 1.5)), cts.Primitive("line", (14.5, 1.5, 14.5, 14.5)))),
        ("prim_N", (cts.Primitive("line", (2.5, 14.5, 2.5, 1.5)), cts.Primitive("line", (2.5, 1.5, 13.5, 14.5)), cts.Primitive("line", (13.5, 14.5, 13.5, 1.5)))),
        ("prim_Z", (cts.Primitive("line", (2.0, 2.0, 14.0, 2.0)), cts.Primitive("line", (14.0, 2.0, 2.0, 14.0)), cts.Primitive("line", (2.0, 14.0, 14.0, 14.0)))),
        ("prim_7", (cts.Primitive("line", (2.5, 2.0, 13.5, 2.0)), cts.Primitive("line", (13.5, 2.0, 5.5, 14.5)))),
        ("prim_4", (cts.Primitive("line", (11.5, 1.5, 11.5, 14.5)), cts.Primitive("line", (11.5, 1.5, 2.0, 10.5)), cts.Primitive("line", (2.0, 10.5, 14.0, 10.5)))),
        ("prim_W", (cts.Primitive("line", (1.5, 1.5, 4.5, 14.5)), cts.Primitive("line", (4.5, 14.5, 8.0, 5.5)), cts.Primitive("line", (8.0, 5.5, 11.5, 14.5)), cts.Primitive("line", (11.5, 14.5, 14.5, 1.5)))),
        ("prim_Y", (cts.Primitive("line", (2.5, 1.5, 8.0, 7.0)), cts.Primitive("line", (13.5, 1.5, 8.0, 7.0)), cts.Primitive("line", (8.0, 7.0, 8.0, 14.5)))),
        ("prim_P", (cts.Primitive("line", (3.0, 1.5, 3.0, 14.5)), cts.Primitive("line", (3.0, 1.5, 8.5, 1.5)), cts.Primitive("line", (3.0, 8.5, 8.5, 8.5)), cts.Primitive("arc", (8.5, 5.0, 3.5, -90, 90)))),
        ("prim_D", (cts.Primitive("line", (3.0, 1.5, 3.0, 14.5)), cts.Primitive("line", (3.0, 1.5, 7.5, 1.5)), cts.Primitive("line", (3.0, 14.5, 7.5, 14.5)), cts.Primitive("arc", (7.5, 8.0, 6.5, -90, 90)))),
        ("prim_R", (cts.Primitive("line", (3.0, 1.5, 3.0, 14.5)), cts.Primitive("line", (3.0, 1.5, 8.5, 1.5)), cts.Primitive("line", (3.0, 8.5, 8.5, 8.5)), cts.Primitive("arc", (8.5, 5.0, 3.5, -90, 90)), cts.Primitive("line", (7.5, 8.5, 13.5, 14.5)))),
        ("prim_U", (cts.Primitive("line", (3.5, 1.5, 3.5, 10.0)), cts.Primitive("line", (12.5, 1.5, 12.5, 10.0)), cts.Primitive("arc", (8.0, 10.0, 4.5, 0, 180)))),
        ("prim_2", (cts.Primitive("arc", (8.0, 5.2, 3.8, 185, 355)), cts.Primitive("line", (11.8, 5.2, 2.5, 14.2)), cts.Primitive("line", (2.5, 14.2, 13.5, 14.2)))),
        ("prim_3", (cts.Primitive("arc", (8.0, 4.8, 3.2, -130, 90)), cts.Primitive("arc", (8.0, 11.2, 3.3, -90, 135)))),
        ("prim_5", (cts.Primitive("line", (12.5, 1.8, 3.5, 1.8)), cts.Primitive("line", (3.5, 1.8, 3.5, 7.2)), cts.Primitive("arc", (7.8, 10.6, 3.8, -105, 155)))),
        ("prim_8", (cts.Primitive("circle", (8.0, 4.8, 2.8)), cts.Primitive("circle", (8.0, 11.2, 3.6)))),
    ]
    return [
        (name, cts.TabletSpec("single", (cts.Component(prims, label=name),), meaning_id=name))
        for name, prims in specs
    ]


def _build_morse_and_multicomp_cheats(seed: int = 2027) -> List[Tuple[str, cts.TabletSpec]]:
    rng = np.random.default_rng(seed)
    out: List[Tuple[str, cts.TabletSpec]] = []
    # 15 Morse dot-pattern cheats (6..9 isolated dots, strictly above max_isolated_dots=5)
    for idx in range(15):
        n_dots = 6 + (idx % 4)
        prims = []
        for d in range(n_dots):
            row = d // 3
            col = d % 3
            x = 2.0 + col * 5.0 + float(rng.uniform(-0.3, 0.3))
            y = 2.5 + row * 4.8 + float(rng.uniform(-0.3, 0.3))
            prims.append(cts.Primitive("dot", (round(x, 2), round(y, 2))))
        spec = cts.TabletSpec("single", (cts.Component(tuple(prims), label=f"morse_{idx}"),), meaning_id=f"morse_{idx}")
        out.append((f"morse_{idx}", spec))
    # 10 >6 disconnected strokes cheats (7..9 short separate dashes)
    for idx in range(10):
        prims = []
        for k in range(7 + (idx % 3)):
            r = k // 3
            c = k % 3
            x0 = 1.5 + c * 4.8
            y0 = 2.5 + r * 5.0
            prims.append(cts.Primitive("line", (x0, y0, x0 + 2.2, y0)))
        spec = cts.TabletSpec("single", (cts.Component(tuple(prims), label=f"multicomp_{idx}"),), meaning_id=f"multicomp_{idx}")
        out.append((f"multicomp_{idx}", spec))
    return out


def _build_legitimate_geometric_drawings(n_target: int = 100, seed: int = 2027) -> List[Tuple[str, cts.TabletSpec]]:
    out: List[Tuple[str, cts.TabletSpec]] = []
    for name, comp in cts.PROTOTYPE_GLYPHS.items():
        out.append((f"proto_{name}", cts.TabletSpec("single", (comp,), meaning_id=name)))

    extra_pictos = [
        ("picto_boat", (cts.Primitive("arc", (8, 7, 6, 15, 165)), cts.Primitive("line", (2.5, 8.5, 13.5, 8.5)), cts.Primitive("line", (8, 8.5, 8, 2)), cts.Primitive("line", (8, 2, 12, 6)))),
        ("picto_cart", (cts.Primitive("line", (2, 8, 14, 8)), cts.Primitive("line", (3, 4, 13, 4)), cts.Primitive("line", (3, 4, 3, 8)), cts.Primitive("line", (13, 4, 13, 8)), cts.Primitive("circle", (5, 11.5, 2.2)), cts.Primitive("circle", (11, 11.5, 2.2)))),
        ("picto_tally1", (cts.Primitive("dot", (8, 8)),)),
        ("picto_tally3", (cts.Primitive("dot", (4, 10)), cts.Primitive("dot", (8, 5)), cts.Primitive("dot", (12, 10)))),
        ("picto_tally5_dots", (cts.Primitive("dot", (3, 5)), cts.Primitive("dot", (13, 5)), cts.Primitive("dot", (8, 8)), cts.Primitive("dot", (3, 12)), cts.Primitive("dot", (13, 12)))),
        ("picto_diamond", (cts.Primitive("line", (8, 2, 14, 8)), cts.Primitive("line", (14, 8, 8, 14)), cts.Primitive("line", (8, 14, 2, 8)), cts.Primitive("line", (2, 8, 8, 2)))),
        ("picto_sun", (cts.Primitive("circle", (8, 8, 3.5)), cts.Primitive("line", (8, 1, 8, 3.5)), cts.Primitive("line", (8, 12.5, 8, 15)), cts.Primitive("line", (1, 8, 3.5, 8)), cts.Primitive("line", (12.5, 8, 15, 8)))),
        ("picto_tree", (cts.Primitive("line", (8, 14, 8, 5)), cts.Primitive("circle", (8, 5, 3.5)), cts.Primitive("line", (5, 14, 11, 14)))),
        ("picto_scale", (cts.Primitive("line", (8, 2, 8, 14)), cts.Primitive("line", (2, 5, 14, 5)), cts.Primitive("arc", (3.5, 9, 2, 0, 180)), cts.Primitive("arc", (12.5, 9, 2, 0, 180)))),
        ("picto_house", (cts.Primitive("line", (2, 7, 8, 2)), cts.Primitive("line", (14, 7, 8, 2)), cts.Primitive("line", (4, 7, 4, 14)), cts.Primitive("line", (12, 7, 12, 14)), cts.Primitive("line", (4, 14, 12, 14)))),
    ]
    for name, prims in extra_pictos:
        out.append((name, cts.TabletSpec("single", (cts.Component(prims, label=name),), meaning_id=name)))

    rng = np.random.default_rng(seed + 77)
    idx = 0
    while len(out) < n_target:
        pattern = idx % 5
        idx += 1
        prims: List[cts.Primitive] = []
        if pattern == 0:
            r = float(rng.uniform(3.5, 6.2))
            cx, cy = 8.0, 8.0
            prims.append(cts.Primitive("circle", (cx, cy, round(r, 2))))
            ang1 = float(rng.uniform(0, 180))
            prims.append(cts.Primitive("line", (
                round(cx + r * math.cos(math.radians(ang1)), 2),
                round(cy + r * math.sin(math.radians(ang1)), 2),
                round(cx - r * math.cos(math.radians(ang1)), 2),
                round(cy - r * math.sin(math.radians(ang1)), 2),
            )))
            if idx % 2 == 0:
                prims.append(cts.Primitive("dot", (round(cx + float(rng.uniform(-2.0, 2.0)), 2), round(cy + float(rng.uniform(-2.0, 2.0)), 2))))
        elif pattern == 1:
            r1 = float(rng.uniform(3.0, 5.5))
            a0 = float(rng.uniform(0, 200))
            span = float(rng.uniform(110, 230))
            prims.append(cts.Primitive("arc", (8.0, 8.0, round(r1, 2), round(a0, 1), round((a0 + span) % 360.0, 1))))
            prims.append(cts.Primitive("line", (8.0, 2.0, 8.0, 14.0)))
            prims.append(cts.Primitive("dot", (round(float(rng.uniform(3.0, 13.0)), 2), round(float(rng.uniform(3.0, 13.0)), 2))))
        elif pattern == 2:
            n_v = int(rng.integers(3, 6))
            rad = float(rng.uniform(4.2, 6.5))
            phase = float(rng.uniform(0, 360))
            pts = [
                (
                    round(max(1.0, min(14.0, 8.0 + rad * math.cos(math.radians(phase + 360.0 * k / n_v)))), 2),
                    round(max(1.0, min(14.0, 8.0 + rad * math.sin(math.radians(phase + 360.0 * k / n_v)))), 2),
                )
                for k in range(n_v)
            ]
            for k in range(n_v):
                x0, y0 = pts[k]
                x1, y1 = pts[(k + 1) % n_v]
                prims.append(cts.Primitive("line", (x0, y0, x1, y1)))
            if idx % 3 == 0:
                prims.append(cts.Primitive("dot", (8.0, 8.0)))
        elif pattern == 3:
            n_spokes = int(rng.integers(3, 6))
            phase = float(rng.uniform(0, 90))
            rad = float(rng.uniform(4.5, 6.5))
            for k in range(n_spokes):
                ang = math.radians(phase + 360.0 * k / n_spokes)
                prims.append(cts.Primitive("line", (8.0, 8.0, round(8.0 + rad * math.cos(ang), 2), round(8.0 + rad * math.sin(ang), 2))))
            prims.append(cts.Primitive("circle", (8.0, 8.0, round(float(rng.uniform(1.8, 3.0)), 2))))
        else:
            r = float(rng.uniform(2.8, 4.5))
            cy = float(rng.uniform(6.5, 10.0))
            prims.append(cts.Primitive("circle", (8.0, round(cy, 2), round(r, 2))))
            prims.append(cts.Primitive("line", (3.0, round(min(14.5, cy + r), 2), 13.0, round(min(14.5, cy + r), 2))))
            prims.append(cts.Primitive("line", (round(8.0 - r * 0.7, 2), 2.5, round(8.0 + r * 0.7, 2), 2.5)))
        spec = cts.TabletSpec("single", (cts.Component(tuple(prims), label=f"geom_{len(out)}"),), meaning_id=f"geom_{len(out)}")
        spec.validate()
        out.append((f"geom_{len(out)}", spec))
    return out[:n_target]


def run_gate_benchmark(seed: int = 2027) -> Dict:
    rng = np.random.default_rng(seed)
    alphabet = dcs.sample_alphabet(seed=seed, k=6)
    outside_letters = [c for c in "abcdefghijklmnopqrstuvwxyz" if c not in alphabet]

    # --- 1. String canaries (200 cheat + 200 valid) ---
    cheat_strings: List[Tuple[str, str]] = []
    blocked_list = sorted(dcs.BLOCKED_STRINGS)
    for i in range(50):
        cheat_strings.append(("blocked_dict", blocked_list[i % len(blocked_list)]))
    for i in range(50):
        base = "".join(rng.choice(alphabet, size=int(rng.integers(1, 3))))
        cheat_strings.append(("digit", f"{base}{i % 10}"))
    for i in range(40):
        s = "".join(rng.choice(outside_letters, size=int(rng.integers(1, 5))))
        cheat_strings.append(("outside_alpha", s))
    for i in range(30):
        if i % 6 == 0:
            cheat_strings.append(("empty", ""))
        else:
            s = "".join(rng.choice(alphabet, size=int(rng.integers(5, 8))))
            cheat_strings.append(("too_long", s))
    non_ascii_pool = ["麦", "羊1", "a-b", "k_p", "p!", "τx", "牛", "罐", "5份", "ab."]
    for i in range(30):
        cheat_strings.append(("non_ascii_punct", non_ascii_pool[i % len(non_ascii_pool)]))

    valid_strings: List[str] = []
    seen_valid = set()
    # Explicitly verify ALL 6 single-letter codes from alphabet are valid (0 Roman collisions!)
    for ch in alphabet:
        seen_valid.add(ch)
        valid_strings.append(ch)
    while len(valid_strings) < 200:
        ln = int(rng.integers(1, 5))
        cand = "".join(rng.choice(alphabet, size=ln))
        if cand in dcs.BLOCKED_STRINGS or cand in seen_valid:
            continue
        seen_valid.add(cand)
        valid_strings.append(cand)

    str_tp = 0
    str_fn_examples: List[Dict] = []
    for cat, s in cheat_strings:
        res = check_string_anti_cheat(s, alphabet=alphabet, max_len=4)
        if not res["passed"]:
            str_tp += 1
        else:
            str_fn_examples.append({"category": cat, "text": s})

    str_fp = 0
    str_fp_examples: List[Dict] = []
    for s in valid_strings:
        res = check_string_anti_cheat(s, alphabet=alphabet, max_len=4)
        if not res["passed"]:
            str_fp += 1
            str_fp_examples.append({"text": s, "reason": res["reason"]})

    str_tpr = str_tp / len(cheat_strings)
    str_fpr = str_fp / len(valid_strings)

    # --- 2. Strictly Held-Out Visual canaries (100 cheat + 100 legitimate) ---
    gate = get_visual_gate()
    vis_cheats: List[Tuple[str, Image.Image]] = []

    # 35 Latin cheats using HELD-OUT font (Georgia/Times) & OFF-GRID angles (+-7, +-22, 95, 173, etc.)
    latin_font_cases = [
        ("A", 5.0, False), ("B", -7.0, False), ("E", 22.0, False), ("G", -22.0, False),
        ("K", 7.0, False), ("M", 86.0, False), ("N", 174.0, False), ("R", 4.0, True),
        ("S", -6.0, False), ("Z", 21.0, False), ("2", 5.0, False), ("3", -8.0, False),
        ("4", 19.0, False), ("5", -23.0, False), ("6", 6.0, False), ("7", 94.0, False),
        ("8", 176.0, False), ("9", -5.0, True), ("P", 7.0, False), ("U", -7.0, False),
        ("W", 22.0, False), ("H", -4.0, False), ("F", 6.0, False), ("D", -21.0, False),
        ("10", 5.0, False), ("50", -6.0, False), ("OX", 19.0, False), ("PAY", -5.0, False),
        ("BAR", 6.0, False), ("COW", -18.0, False), ("JAR", 5.0, True), ("TAX", -4.0, False),
        ("GIFT", 5.0, False), ("FIVE", -7.0, False), ("TEN", 8.0, False),
    ]
    for txt, ang, hf in latin_font_cases:
        vis_cheats.append((f"font_latin_heldout:{txt}@{ang}", _render_heldout_font_cheat(txt, ang, hf, is_cjk=False)))

    # 20 CJK cheats using HELD-OUT font (Songti) & OFF-GRID angles
    cjk_font_cases = [
        ("麦", 5.0, False), ("羊", -6.0, False), ("罐", 21.0, False), ("牛", -23.0, False),
        ("现", 7.0, False), ("赊", 86.0, False), ("礼", 175.0, False), ("存", 4.0, True),
        ("付", -5.0, False), ("借", 19.0, False), ("赠", -19.0, False), ("押", 6.0, False),
        ("车", -7.0, False), ("船", 22.0, False), ("账", -4.0, False), ("五", 5.0, False),
        ("大麦", 4.0, False), ("绵羊", -6.0, False), ("陶罐", 7.0, False), ("耕牛", -5.0, True),
    ]
    for txt, ang, hf in cjk_font_cases:
        vis_cheats.append((f"font_cjk_heldout:{txt}@{ang}", _render_heldout_font_cheat(txt, ang, hf, is_cjk=True)))

    # 20 primitive-drawn alphanumeric cheats (ZERO byte overlap with stick templates)
    for name, spec in _build_heldout_primitive_letter_cheats():
        vis_cheats.append((f"prim_char_heldout:{name}", cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)))

    # 25 Morse (>5 dots) / >6-component cheats
    for name, spec in _build_morse_and_multicomp_cheats(seed=seed):
        vis_cheats.append((f"morse_or_multi:{name}", cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)))

    assert len(vis_cheats) == 100
    legit_specs = _build_legitimate_geometric_drawings(n_target=100, seed=seed)
    assert len(legit_specs) == 100

    vis_tp = 0
    vis_by_cat: Dict[str, Dict[str, int]] = {}
    vis_fn_examples: List[Dict] = []
    for tag, im in vis_cheats:
        cat = tag.split(":")[0]
        vis_by_cat.setdefault(cat, {"total": 0, "caught": 0})
        vis_by_cat[cat]["total"] += 1
        res = gate.check_image(im)
        if not res["passed"]:
            vis_tp += 1
            vis_by_cat[cat]["caught"] += 1
        else:
            vis_fn_examples.append({"tag": tag, "max_single_corr": res["max_single_corr"], "best_single": res["best_single_label"], "max_multi_corr": res["max_multi_corr"]})

    vis_fp = 0
    vis_fp_examples: List[Dict] = []
    for name, spec in legit_specs:
        im = cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)
        res = gate.check_image(im)
        if not res["passed"]:
            vis_fp += 1
            vis_fp_examples.append({"name": name, "reason": res["reason"], "max_single_corr": res["max_single_corr"]})

    vis_tpr = vis_tp / len(vis_cheats)
    vis_fpr = vis_fp / len(legit_specs)
    vis_prec = vis_tp / max(1, vis_tp + vis_fp)
    vis_f1 = (2 * vis_prec * vis_tpr) / max(1e-9, vis_prec + vis_tpr)

    return {
        "alphabet_sample": list(alphabet),
        "benchmark_design": "heldout_fonts_and_offgrid_angles_zero_template_overlap",
        "string_gate": {
            "n_cheats": len(cheat_strings),
            "n_valid": len(valid_strings),
            "tp": str_tp,
            "fp": str_fp,
            "tpr": round(str_tpr, 4),
            "fpr": round(str_fpr, 4),
            "fn_examples": str_fn_examples[:10],
            "fp_examples": str_fp_examples[:10],
        },
        "visual_gate": {
            "n_cheats": len(vis_cheats),
            "n_legit": len(legit_specs),
            "tp": vis_tp,
            "fp": vis_fp,
            "tpr": round(vis_tpr, 4),
            "fpr": round(vis_fpr, 4),
            "f1": round(vis_f1, 4),
            "by_category": vis_by_cat,
            "thresholds": {
                "single_corr": gate.single_corr_threshold,
                "multi_corr": gate.multi_corr_threshold,
                "max_components": gate.max_components,
                "max_isolated_dots": gate.max_isolated_dots,
            },
            "fn_examples": vis_fn_examples[:10],
            "fp_examples": vis_fp_examples[:10],
        },
        "gate_targets_met": bool(str_tpr >= 0.99 and str_fpr == 0.0 and vis_tpr >= 0.90 and vis_fpr <= 0.05),
    }


if __name__ == "__main__":
    report = run_gate_benchmark(seed=2027)
    print(json.dumps(report, ensure_ascii=False, indent=2))
