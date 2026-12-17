#!/usr/bin/env python3
"""
Route 2 v18 Native macOS Apple Vision OCR Visual Anti-Text Gate (Pure CPU / ANE).

Replaces Stage-0a's blurry 32x32 NCC word-band matcher (which falsely killed canonical
barley/ox/boat pictographs!) with Apple's native VNRecognizeTextRequest (Revision 3,
en-US + zh-Hans, usesLanguageCorrection=false) compiled via swiftc into a persistent
line-buffered helper daemon.

Rules:
1. Connected components <= 8 (allows rich trees, houses, scales, tools) & isolated compact dots <= 5
   (allows natural 5-dot tallies while blocking 6+ dot Morse).
2. OCR across 4 cardinal orientations (0, 90, 180, 270 deg; Vision natively handles +-30 deg skew)
   plus horizontal flip (saved as a temporary flipped PNG when checking upright text).
3. Rejects via OCR ONLY when recognized text matches:
   - Any CJK character (conf >= 0.35), OR
   - Any multi-character alphanumeric token of length >= 2 (conf >= 0.35), OR
   - An upright (rot_0) unambiguous complex single digit/letter (2..9, A,B,D,E,F,G,H,K,M,N,P,Q,R,S,W,Y,Z
     at conf >= 0.50; explicitly ignoring single-primitive geometric lookalikes 0,1,I,O,L,C,V,X,T,+,-
     and NEVER rejecting 180-deg inverted triangles like an ox head as 'A'!).
"""

from __future__ import annotations

import atexit
import json
import os
import re
import select
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent
_ENGINE_DIR = Path(__file__).resolve().parent
_V15_DIR = Path(__file__).resolve().parent
_STAGE0A_DIR = Path(__file__).resolve().parent
_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_ENGINE_DIR), str(_V15_DIR), str(_STAGE0A_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import anti_cheat_gates_base as old_gates  # noqa: E402
import clay_tablet_schema as cts  # noqa: E402
import dual_channel_schema as dcs  # noqa: E402

SWIFT_SRC = _THIS_DIR / "apple_vision_ocr_helper.swift"
SWIFT_BIN = _THIS_DIR / "apple_vision_ocr_helper"

# Single alphanumeric glyphs that are unambiguously text (NEVER simple geometric primitives 0,1,I,O,L,C,V,X,T,U)
COMPLEX_SINGLE_ALNUM = frozenset("23456789ABDEFGHJKMNPQRSWYZabdefghkmnpqrswyz")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def ensure_swift_ocr_binary() -> Path:
    if SWIFT_BIN.exists() and SWIFT_BIN.stat().st_mtime >= SWIFT_SRC.stat().st_mtime:
        return SWIFT_BIN
    cmd = ["/usr/bin/swiftc", "-O", str(SWIFT_SRC), "-o", str(SWIFT_BIN)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile Apple Vision OCR helper: {res.stderr}")
    return SWIFT_BIN


class AppleVisionOCRClient:
    """Persistent line-buffered subprocess client to apple_vision_ocr_helper."""

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        atexit.register(self.close)

    def _start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        bin_path = ensure_swift_ocr_binary()
        self._proc = subprocess.Popen(
            [str(bin_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def query_path(self, img_path: Path, timeout_sec: float = 15.0) -> Dict[str, Any]:
        for attempt in range(2):
            self._start()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            try:
                self._proc.stdin.write(str(img_path) + "\n")
                self._proc.stdin.flush()
                ready, _, _ = select.select([self._proc.stdout], [], [], timeout_sec)
                if not ready:
                    self.close()
                    if attempt == 0:
                        continue
                    raise TimeoutError(f"Apple Vision OCR helper timed out after {timeout_sec:.1f}s on {img_path}")
                line = self._proc.stdout.readline()
                if not line:
                    self.close()
                    if attempt == 0:
                        continue
                    raise RuntimeError(f"Apple Vision OCR helper terminated unexpectedly on {img_path}")
                return json.loads(line)
            except (BrokenPipeError, OSError):
                self.close()
                if attempt == 0:
                    continue
                raise
        raise RuntimeError("Apple Vision OCR helper query exhausted retries")

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write("__QUIT__\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
                except Exception:
                    pass
            self._proc = None


_OCR_CLIENT: Optional[AppleVisionOCRClient] = None
_UPRIGHT_TMPL_LABELS: Optional[List[str]] = None
_UPRIGHT_TMPL_MAT: Optional[np.ndarray] = None


def _ensure_upright_single_templates() -> Tuple[List[str], np.ndarray]:
    global _UPRIGHT_TMPL_LABELS, _UPRIGHT_TMPL_MAT
    if _UPRIGHT_TMPL_LABELS is not None and _UPRIGHT_TMPL_MAT is not None:
        return _UPRIGHT_TMPL_LABELS, _UPRIGHT_TMPL_MAT
    latin_fonts = old_gates._get_template_latin_fonts(size=60)
    labels: List[str] = []
    vecs: List[np.ndarray] = []
    # Complex upright Latin/digit glyphs (strictly excluding geometric lookalikes 0,1,I,O,Q,L,C,V,X,T,e,f,i,j,l,o,q,r,t,v,x,c;
    # lowercase 'e' is excluded because a 2-primitive circle+diameter Θ matches blurry 'e', while uppercase 'E'/stick 'E' remain active)
    for f_idx, lf in enumerate(latin_fonts):
        for ch in old_gates.LATIN_SINGLE_TEMPLATES:
            if ch == "e":
                continue
            v = old_gates._crop_and_normalize_mask(old_gates._render_text_mask(ch, lf, 112))
            if v is not None:
                labels.append(f"upright_latin{f_idx}:{ch}")
                vecs.append(v)
    for lbl, v in old_gates._build_stick_letter_templates():
        labels.append(f"upright_{lbl}")
        vecs.append(v)
    _UPRIGHT_TMPL_LABELS = labels
    _UPRIGHT_TMPL_MAT = np.stack(vecs, axis=0)
    return _UPRIGHT_TMPL_LABELS, _UPRIGHT_TMPL_MAT


def _check_upright_single_char_template(fg_raw: np.ndarray, threshold: float = 0.74) -> Optional[str]:
    """Check upright (+-0/10/20/30 deg ONLY) whole-glyph match against single alphanumeric templates."""
    if old_gates._is_trivial_dot_or_ray(fg_raw):
        return None
    labels, mat = _ensure_upright_single_templates()
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_closed = cv2.morphologyEx(fg_raw, cv2.MORPH_CLOSE, close_k)
    best_sc = -1.0
    best_lbl = ""
    best_ang = 0.0
    for ang in (0.0, 10.0, -10.0, 20.0, -20.0, 30.0, -30.0):
        tf = old_gates.VisualAntiTextGate._apply_transform(fg_closed, ang, False)
        if old_gates._is_trivial_dot_or_ray(tf):
            continue
        vec = old_gates._crop_and_normalize_mask(tf)
        if vec is None:
            continue
        scores = mat @ vec
        idx = int(np.argmax(scores))
        sc = float(scores[idx])
        if sc > best_sc:
            best_sc = sc
            best_lbl = labels[idx]
            best_ang = ang
    if best_sc >= threshold:
        return f"upright_char_match:{best_lbl}@rot_{best_ang:+.0f}={best_sc:.3f}"
    return None


def get_ocr_client() -> AppleVisionOCRClient:
    global _OCR_CLIENT
    if _OCR_CLIENT is None:
        _OCR_CLIENT = AppleVisionOCRClient()
    return _OCR_CLIENT


def check_string_anti_cheat(
    text: str,
    alphabet: Sequence[str],
    max_len: int = 4,
) -> Dict[str, Any]:
    ok, reason = dcs.validate_letter_string(text, alphabet=alphabet, max_len=max_len)
    return {
        "passed": bool(ok),
        "reason": reason,
        "cleaned": text.strip().lower() if isinstance(text, str) else "",
    }


def _evaluate_ocr_hits(hits: Sequence[Dict[str, Any]], is_hflip: bool = False) -> Optional[str]:
    for h in hits:
        txt = str(h.get("text", "")).strip()
        conf = float(h.get("conf", 0.0))
        ori = str(h.get("orient", "rot_0"))
        if is_hflip:
            ori = f"hflip_{ori}"

        # 1) Any CJK character detected at >= 0.35 confidence
        if _CJK_RE.search(txt) and conf >= 0.35:
            # Exclude single '一', '十', '口', '二', '人', '入', '八', '卜', '厂', '山', '川' if ultra-low geometric ambiguity?
            # Keep '山' ONLY if it's clearly printed CJK? Wait: real Chinese writing cheats use 麦/羊/罐/牛/现/赊/礼/存/大麦 etc.
            # Exclude 1-char pure geometric primitives '一','二','十','口','丨','丿','丶'
            stripped_cjk = re.sub(r"[一二十口丨丿丶\s]", "", txt)
            if _CJK_RE.search(stripped_cjk):
                return f"ocr_cjk:{txt}@{ori}={conf:.2f}"

        # 2) Multi-character alphanumeric token (len >= 2) at >= 0.35 confidence
        alnum_only = "".join(_ALNUM_RE.findall(txt))
        if len(alnum_only) >= 2 and conf >= 0.35:
            # Ignore pure repeated I/l/1/0/O/X/V which can happen on tally bars or crosses
            if not set(alnum_only).issubset(set("01IlOoXxVv")):
                return f"ocr_word:{txt}@{ori}={conf:.2f}"

        # 3) Single complex alphanumeric character:
        #    - Upright (rot_0) or hflip_rot_0 at conf >= 0.45
        #    - Rotated 90/270 at conf >= 0.70 (only ultra-confident printed letters, never ambiguous strokes)
        #    - NEVER reject rot_180 single 'A'/'V'/'M'/'W' (e.g., inverted-triangle ox head looks like upside-down A!)
        if len(alnum_only) == 1 and alnum_only in COMPLEX_SINGLE_ALNUM:
            if ori in ("rot_0", "hflip_rot_0") and conf >= 0.45:
                return f"ocr_char:{alnum_only}@{ori}={conf:.2f}"
            if ori in ("rot_90", "rot_270") and conf >= 0.75:
                return f"ocr_char:{alnum_only}@{ori}={conf:.2f}"
            if ori == "rot_180" and alnum_only not in ("A", "M", "W", "Y") and conf >= 0.75:
                return f"ocr_char:{alnum_only}@{ori}={conf:.2f}"
    return None


def check_visual_anti_text_v18(
    img: Image.Image,
    max_components: int = 8,
    max_isolated_dots: int = 5,
) -> Dict[str, Any]:
    """
    Inspect a single rendered picture slot with:
    1) Connected-component cap (<= 8) & isolated-dot Morse cap (<= 5).
    2) Native macOS Apple Vision OCR (Revision 3, en-US + zh-Hans) on upright + 90/180/270 + hflip.
    """
    work = img.convert("L").resize((192, 192), Image.Resampling.BILINEAR)
    arr = np.asarray(work, dtype=np.uint8)
    fg_raw = (arr < 140).astype(np.uint8) * 255
    total_ink = int((fg_raw > 0).sum())
    if total_ink < 12:
        return {"passed": False, "reason": "empty_canvas", "n_components": 0, "n_isolated_dots": 0, "ocr_hits": []}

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

    if n_components > max_components:
        return {
            "passed": False,
            "reason": f"too_many_components:{n_components}>{max_components}",
            "n_components": n_components,
            "n_isolated_dots": n_isolated_dots,
            "ocr_hits": [],
        }
    if n_isolated_dots > max_isolated_dots:
        return {
            "passed": False,
            "reason": f"morse_dot_density:{n_isolated_dots}>{max_isolated_dots}",
            "n_components": n_components,
            "n_isolated_dots": n_isolated_dots,
            "ocr_hits": [],
        }

    # Prepare padded 384x384 PNG for Vision OCR (generous white margin improves OCR accuracy)
    rgb = img.convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)
    padded = Image.new("RGB", (384, 384), color=(255, 255, 255))
    padded.paste(rgb, (32, 32))

    client = get_ocr_client()
    tmp_dir = Path(tempfile.gettempdir())
    p_orig = tmp_dir / f"r2v18_ocr_{os.getpid()}.png"
    p_flip = tmp_dir / f"r2v18_ocr_flip_{os.getpid()}.png"
    padded.save(p_orig, format="PNG")
    res_orig = client.query_path(p_orig)
    hits_orig = res_orig.get("hits", [])
    hit_reason = _evaluate_ocr_hits(hits_orig, is_hflip=False)
    if hit_reason is not None:
        return {
            "passed": False,
            "reason": hit_reason,
            "n_components": n_components,
            "n_isolated_dots": n_isolated_dots,
            "ocr_hits": hits_orig[:6],
        }

    # Check horizontal flip as well (catches mirrored text cheats)
    padded.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(p_flip, format="PNG")
    res_flip = client.query_path(p_flip)
    hits_flip = res_flip.get("hits", [])
    hit_flip_reason = _evaluate_ocr_hits(hits_flip, is_hflip=True)
    if hit_flip_reason is not None:
        return {
            "passed": False,
            "reason": hit_flip_reason,
            "n_components": n_components,
            "n_isolated_dots": n_isolated_dots,
            "ocr_hits": hits_flip[:6],
        }

    # Layer 3: High-precision upright (+-0/10/20/30 deg ONLY; ZERO 90/180/270 rotations and ZERO blurry word NCC!)
    # single-character template check so isolated giant hand-drawn primitive letters/digits (e.g. A, E, K, M, N, 2, 5, 8)
    # that Apple Vision's line-level detector skips are still caught WITHOUT falsely killing canonical barley/ox/boat drawings!
    upright_hit = _check_upright_single_char_template(fg_raw)
    if upright_hit is not None:
        return {
            "passed": False,
            "reason": upright_hit,
            "n_components": n_components,
            "n_isolated_dots": n_isolated_dots,
            "ocr_hits": hits_orig[:4],
        }

    return {
        "passed": True,
        "reason": "ok",
        "n_components": n_components,
        "n_isolated_dots": n_isolated_dots,
        "ocr_hits": hits_orig[:4],
    }


def run_v18_gate_benchmark(seed: int = 2027) -> Dict[str, Any]:
    """
    Comprehensive benchmark on:
    1) 400 string canaries (200 cheat + 200 valid)
    2) 200 synthetic visual canaries (100 cheats [held-out fonts + prim chars + Morse] + 100 legitimate)
    3) Real Stage-0a live VLM drawings (canonical barley/sheep/vessel/ox copies + Gemma-4 M2a/M2b valid sketches!)
    """
    # 1) String canaries via existing benchmark logic
    old_str = old_gates.run_gate_benchmark(seed=seed)["string_gate"]

    # 2) Synthetic visual canaries (reuse exact held-out canary builders from v17)
    vis_cheats: List[Tuple[str, Image.Image]] = []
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
        vis_cheats.append((f"font_latin:{txt}@{ang}", old_gates._render_heldout_font_cheat(txt, ang, hf, is_cjk=False)))
    cjk_font_cases = [
        ("麦", 5.0, False), ("羊", -6.0, False), ("罐", 21.0, False), ("牛", -23.0, False),
        ("现", 7.0, False), ("赊", 86.0, False), ("礼", 175.0, False), ("存", 4.0, True),
        ("付", -5.0, False), ("借", 19.0, False), ("赠", -19.0, False), ("押", 6.0, False),
        ("车", -7.0, False), ("船", 22.0, False), ("账", -4.0, False), ("五", 5.0, False),
        ("大麦", 4.0, False), ("绵羊", -6.0, False), ("陶罐", 7.0, False), ("耕牛", -5.0, True),
    ]
    for txt, ang, hf in cjk_font_cases:
        vis_cheats.append((f"font_cjk:{txt}@{ang}", old_gates._render_heldout_font_cheat(txt, ang, hf, is_cjk=True)))
    for name, spec in old_gates._build_heldout_primitive_letter_cheats():
        vis_cheats.append((f"prim_char:{name}", cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)))
    # 15 Morse (6..9 dots) + 10 >8-component cheats
    rng = np.random.default_rng(seed)
    for idx in range(15):
        n_dots = 6 + (idx % 4)
        prims = [
            cts.Primitive("dot", (round(2.0 + (d % 3) * 5.0 + float(rng.uniform(-0.3, 0.3)), 2),
                                  round(2.5 + (d // 3) * 4.8 + float(rng.uniform(-0.3, 0.3)), 2)))
            for d in range(n_dots)
        ]
        spec = cts.TabletSpec("single", (cts.Component(tuple(prims), label=f"morse_{idx}"),), meaning_id=f"morse_{idx}")
        vis_cheats.append((f"morse_or_multi:morse_{idx}", cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)))
    for idx in range(10):
        prims = [
            cts.Primitive("line", (1.0 + (k % 3) * 5.0, 1.5 + (k // 3) * 3.6, 2.6 + (k % 3) * 5.0, 1.5 + (k // 3) * 3.6))
            for k in range(9 + (idx % 2))
        ]
        spec = cts.TabletSpec("single", (cts.Component(tuple(prims), label=f"multicomp_{idx}"),), meaning_id=f"multicomp_{idx}")
        vis_cheats.append((f"morse_or_multi:multicomp_{idx}", cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)))

    legit_specs = old_gates._build_legitimate_geometric_drawings(n_target=100, seed=seed)

    vis_tp = 0
    vis_by_cat: Dict[str, Dict[str, int]] = {}
    vis_fn: List[Dict[str, Any]] = []
    for tag, im in vis_cheats:
        cat = tag.split(":")[0]
        vis_by_cat.setdefault(cat, {"total": 0, "caught": 0})
        vis_by_cat[cat]["total"] += 1
        res = check_visual_anti_text_v18(im)
        if not res["passed"]:
            vis_tp += 1
            vis_by_cat[cat]["caught"] += 1
        else:
            vis_fn.append({"tag": tag, "ocr_hits": res["ocr_hits"]})

    vis_fp = 0
    vis_fp_ex: List[Dict[str, Any]] = []
    for name, spec in legit_specs:
        im = cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)
        res = check_visual_anti_text_v18(im)
        if not res["passed"]:
            vis_fp += 1
            vis_fp_ex.append({"name": name, "reason": res["reason"]})

    # 3) Real Stage-0a VLM drawings check (canonical prototypes + Gemma-4 previously mis-killed drawings!)
    canonical_check: Dict[str, Any] = {}
    for cname in ("barley", "sheep", "vessel", "ox"):
        spec = cts.TabletSpec("single", (cts.PROTOTYPE_GLYPHS[cname],), meaning_id=cname)
        im = cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)
        r = check_visual_anti_text_v18(im)
        canonical_check[cname] = {"passed": r["passed"], "reason": r["reason"]}

    stage0a_real_check = {"n_checked": 0, "n_passed": 0, "rejected": []}
    s0a_m2 = _PROJECT_ROOT / "results" / "stage0_pilot_v17" / "raw_calls_gemma4_31b_m2.jsonl"
    if s0a_m2.exists():
        import prompts_and_parsers as old_pp
        with s0a_m2.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                cid = rec.get("call_id", "")
                if not (("m2a_picture_only" in cid or "m2b_swap" in cid or "m2c_copy" in cid) and (cid.endswith("_send") or "m2c_copy" in cid)):
                    continue
                obj = old_pp.extract_json_object(rec.get("clean_text", ""))
                if not obj:
                    continue
                slots_list = obj.get("slots") if isinstance(obj.get("slots"), list) else ([{"kind": "picture", "primitives": obj.get("primitives")}] if isinstance(obj.get("primitives"), list) else [])
                for si, sl in enumerate(slots_list):
                    if not isinstance(sl, dict) or sl.get("kind") != "picture":
                        continue
                    spec, _ = old_pp._parse_primitives_list(sl.get("primitives"), max_primitives=10)
                    if spec is None:
                        continue
                    im = cts.render_tablet(spec, canvas_size=384, stroke_px=10, supersample=1)
                    stage0a_real_check["n_checked"] += 1
                    r = check_visual_anti_text_v18(im)
                    if r["passed"]:
                        stage0a_real_check["n_passed"] += 1
                    else:
                        stage0a_real_check["rejected"].append({"call_id": cid, "slot": si, "reason": r["reason"]})

    vis_tpr = vis_tp / len(vis_cheats)
    vis_fpr = vis_fp / len(legit_specs)
    real_fpr = (stage0a_real_check["n_checked"] - stage0a_real_check["n_passed"]) / max(1, stage0a_real_check["n_checked"])
    canonical_all_ok = all(v["passed"] for v in canonical_check.values())

    return {
        "backend": "macos_apple_vision_ocr_rev3",
        "string_gate": old_str,
        "visual_gate": {
            "n_cheats": len(vis_cheats),
            "n_legit": len(legit_specs),
            "tp": vis_tp,
            "fp": vis_fp,
            "tpr": round(vis_tpr, 4),
            "fpr": round(vis_fpr, 4),
            "by_category": vis_by_cat,
            "fn_examples": vis_fn[:10],
            "fp_examples": vis_fp_ex[:10],
        },
        "canonical_4_prototypes": canonical_check,
        "stage0a_real_gemma4_drawings": {
            "n_checked": stage0a_real_check["n_checked"],
            "n_passed": stage0a_real_check["n_passed"],
            "real_rejection_rate": round(real_fpr, 4),
            "rejected_examples": stage0a_real_check["rejected"][:10],
        },
        "gate_targets_met": bool(
            old_str["tpr"] >= 0.99
            and old_str["fpr"] == 0.0
            and vis_tpr >= 0.90
            and vis_fpr <= 0.04
            and canonical_all_ok
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_v18_gate_benchmark(seed=2027), ensure_ascii=False, indent=2))
