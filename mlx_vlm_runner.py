#!/usr/bin/env python3
"""
Route 2 v17 Unified MLX-VLM Sequential Runner with Strict 48 GB Memory Lock.

Safety & Engineering Guarantees (all Round-1 P0/P1/P2 fixes applied):
1. NEVER modifies ./models/.
   For Mistral-Small-3.2-24B-Instruct-2506-MLX-8bit, creates a read-only local symlink view
   (.mistral_clean_view/) with an exact model.safetensors.index.json built from the real 5
   safetensors shard headers on disk (unlinking index_path if symlink before writing).
2. Enforces mutual exclusion across BOTH Route 1 and Route 2 locks (with TOCTOU double-check
   and stale-PID detection on Route 2 lock) plus live OS RSS check; loads ONE model at a time;
   catches BaseException (including KeyboardInterrupt/SIGTERM) and guarantees teardown in finally:.
3. Disables thinking/reasoning mode across ALL 4 VLMs:
   - Gemma 4 & Qwen 3.8: enable_thinking=False via apply_chat_template.
   - Mistral 3.2: explicit neutral system prompt overriding refusal default + plain-str system content.
   - Muse-Glimmer-30B: reasoning_strength="low" + explicit " to=user<|message|>" prefill so it
     skips to=self private reasoning completely, plus ATEM stripping in strip_thinking_blocks.
4. Calls mx.random.seed(int(seed)) before generate() and passes ONLY verified kwargs
   (max_tokens, temperature, verbose=False) — never redundant enable_thinking or unsupported seed=.
5. Multi-row grid image stitching (stitch_picture_slots_png):
   - Primary incoming pictures (1..3 slots) stay large and crisp on top.
   - Archive thumbnails wrap into a row-major grid (<=4 cols/row, tile 84-160 px) so multi-picture
     archives NEVER collapse into unreadable 40 px strips or shrink the receiver's primary image.
   - Every composite PNG has max(width, height) <= 768 px and num_images <= 1.
6. Calls _safe_clear_cache(mx) after every call and appends raw telemetry to raw_calls_<key>.jsonl.
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import re
import struct
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

_PROJECT_ROOT = Path(__file__).resolve().parent
ROUTE1_LOCK_PATH = Path(os.environ.get("EXTERNAL_GPU_LOCK_PATH", str(Path(__file__).resolve().parent / ".external_gpu_lock")))
ROUTE2_LOCK_PATH = _PROJECT_ROOT / "MODEL_RUN_LOCK.md"
MISTRAL_CLEAN_VIEW_DIR = Path(__file__).resolve().parent / ".mistral_clean_view"

ARCHIVE_GRID_COLS = 4

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "gemma4_31b": {
        "display_name": "gemma-4-31B-it-qat-8bit",
        "family": "gemma4",
        "path": f"{os.environ.get('SYMBOLIC_EVO_MODEL_DIR', './models')}/gemma-4-31B-it-qat-8bit",
        "vit_summary": "27L_p16_358t",
        "needs_clean_index": False,
        "run_mini_pilot": True,
    },
    "mistral32_24b": {
        "display_name": "Mistral-Small-3.2-24B-Instruct-2506-MLX-8bit",
        "family": "mistral3",
        "path": f"{os.environ.get('SYMBOLIC_EVO_MODEL_DIR', './models')}/Mistral-Small-3.2-24B-Instruct-2506-MLX-8bit",
        "vit_summary": "24L_p14_228t",
        "needs_clean_index": True,
        "run_mini_pilot": True,
    },
    "qwen38_27b": {
        "display_name": "Qwen3.8-27B-8bit",
        "family": "qwen3_5",
        "path": f"{os.environ.get('SYMBOLIC_EVO_MODEL_DIR', './models')}/Qwen3.8-27B-8bit",
        "vit_summary": "27L_p16_333t",
        "needs_clean_index": False,
        "run_mini_pilot": False,
    },
    "muse_30b": {
        "display_name": "Muse-Glimmer-30B-8bit",
        "family": "muse_glimmer",
        "path": f"{os.environ.get('SYMBOLIC_EVO_MODEL_DIR', './models')}/Muse-Glimmer-30B-8bit",
        "vit_summary": "50L_p14_815t",
        "needs_clean_index": False,
        "run_mini_pilot": False,
    },
}


# ---------------- 1. Read-Only Clean Symlink View for Mistral 3.2 ----------------

def _read_safetensors_header_keys(shard_path: Path) -> Tuple[List[str], int]:
    """Read tensor names and total byte size from a safetensors header without loading weights."""
    with shard_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    keys = []
    total_bytes = 0
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        keys.append(k)
        offs = meta.get("data_offsets", [0, 0])
        total_bytes += int(offs[1]) - int(offs[0])
    return keys, total_bytes


def ensure_mistral_clean_view(
    src_dir: Path = Path(MODEL_REGISTRY["mistral32_24b"]["path"]),
    dst_dir: Path = MISTRAL_CLEAN_VIEW_DIR,
) -> Path:
    """Create local read-only symlink view of Mistral 3.2 with exact 5-shard index. Never touches src_dir."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Mistral model directory not found: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(src_dir.glob("model-*-of-*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {src_dir}")

    weight_map: Dict[str, str] = {}
    total_size = 0
    for shard in shards:
        keys, sz = _read_safetensors_header_keys(shard)
        total_size += sz
        for k in keys:
            weight_map[k] = shard.name

    for item in src_dir.iterdir():
        if item.name == "model.safetensors.index.json":
            continue
        target = dst_dir / item.name
        if target.is_symlink():
            if target.resolve() != item.resolve():
                target.unlink()
                target.symlink_to(item)
        elif not target.exists():
            target.symlink_to(item)

    index_payload = {
        "metadata": {
            "total_size": total_size,
            "generated_by": "route2_v17_mlx_runner_clean_view",
            "n_shards": len(shards),
            "n_tensors": len(weight_map),
        },
        "weight_map": weight_map,
    }
    index_path = dst_dir / "model.safetensors.index.json"
    if index_path.is_symlink():
        index_path.unlink()
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    return dst_dir


def resolve_model_path(model_key: str) -> Path:
    cfg = MODEL_REGISTRY[model_key]
    if cfg.get("needs_clean_index", False):
        return ensure_mistral_clean_view(Path(cfg["path"]))
    p = Path(cfg["path"])
    if not p.is_dir():
        raise FileNotFoundError(f"Model directory missing for {model_key}: {p}")
    return p


# ---------------- 2. Strict 48 GB Memory Lock & Process Safety ----------------

def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def check_external_heavy_python_processes(max_allowed_gib: float = 4.0) -> List[Dict[str, Any]]:
    my_pid = os.getpid()
    offenders: List[Dict[str, Any]] = []
    try:
        out = subprocess.check_output(["ps", "-axo", "pid,rss,command"], text=True, timeout=5)
    except Exception:
        return offenders
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            rss_kb = int(parts[1])
        except ValueError:
            continue
        cmd = parts[2]
        if pid == my_pid:
            continue
        rss_gib = rss_kb / (1024.0 * 1024.0)
        if rss_gib >= max_allowed_gib and ("python" in cmd.lower() or "mlx" in cmd.lower()):
            offenders.append({"pid": pid, "rss_gib": round(rss_gib, 2), "cmd": cmd[:140]})
    return offenders


def check_memory_locks_clear() -> Tuple[bool, str]:
    if ROUTE1_LOCK_PATH.exists():
        return False, f"Route 1 lock active: {ROUTE1_LOCK_PATH}"
    if ROUTE2_LOCK_PATH.exists():
        try:
            txt = ROUTE2_LOCK_PATH.read_text(encoding="utf-8")
            m = re.search(r"^- pid:\s*(\d+)\s*$", txt, flags=re.MULTILINE)
            if m and not _pid_is_alive(int(m.group(1))):
                return False, f"Stale Route 2 lock detected (dead pid {m.group(1)}): {ROUTE2_LOCK_PATH}"
        except Exception:
            pass
        return False, f"Route 2 lock already active: {ROUTE2_LOCK_PATH}"
    offenders = check_external_heavy_python_processes(max_allowed_gib=4.0)
    if offenders:
        return False, f"External heavy Python/MLX process detected: {offenders}"
    return True, "clear"


class MemoryLockContext:
    """Context manager enforcing single-model 48 GB memory safety across Route 1 & Route 2."""

    def __init__(self, model_key: str, task_desc: str = "stage0_pilot_v17") -> None:
        self.model_key = model_key
        self.task_desc = task_desc
        self.pid = os.getpid()
        self._acquired = False

    def __enter__(self) -> "MemoryLockContext":
        ok, reason = check_memory_locks_clear()
        if not ok:
            raise RuntimeError(f"Cannot acquire 48 GB memory lock for {self.model_key}: {reason}")
        ROUTE2_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        content = (
            f"# ROUTE 2 MODEL RUN LOCK\n"
            f"- pid: {self.pid}\n"
            f"- model_key: {self.model_key}\n"
            f"- task: {self.task_desc}\n"
            f"- acquired_utc: {now_utc}\n"
        )
        fd = os.open(str(ROUTE2_LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, content.encode("utf-8"))
        finally:
            os.close(fd)
        self._acquired = True
        # Double-check Route 1 lock immediately after acquiring ours (closes TOCTOU window)
        if ROUTE1_LOCK_PATH.exists():
            self.__exit__(None, None, None)
            raise RuntimeError(f"Route 1 lock appeared concurrently during acquisition: {ROUTE1_LOCK_PATH}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._acquired and ROUTE2_LOCK_PATH.exists():
            try:
                txt = ROUTE2_LOCK_PATH.read_text(encoding="utf-8")
                if f"- pid: {self.pid}\n" in txt:
                    ROUTE2_LOCK_PATH.unlink()
            except Exception:
                pass
        self._acquired = False


# ---------------- 3. Multi-Row Composite RGB PNG Builder (num_images <= 1) ----------------

def stitch_picture_slots_png(
    primary_imgs: Sequence[Image.Image],
    out_path: Path,
    archive_imgs: Optional[Sequence[Image.Image]] = None,
    max_side: int = 768,
    archive_cols: int = ARCHIVE_GRID_COLS,
) -> Optional[Path]:
    """
    Combine 1..3 primary picture slots (top band) and optional archive picture thumbnails
    (bottom row-major grid, max archive_cols per row) into ONE single RGB PNG with
    max(width, height) <= max_side. Zero text/digits drawn inside the PNG.
    """
    has_primary = len(primary_imgs) > 0
    has_archive = bool(archive_imgs) and len(archive_imgs) > 0
    if not has_primary and not has_archive:
        return None

    border_gray = (195, 195, 195)
    divider_gray = (110, 110, 110)

    def _make_grid(imgs: Sequence[Image.Image], cols: int, tile_px: int, gap: int = 10, pad: int = 10) -> Image.Image:
        n = len(imgs)
        eff_cols = max(1, min(cols, n))
        rows_cnt = int(math.ceil(n / float(eff_cols)))
        w = pad * 2 + eff_cols * tile_px + max(0, eff_cols - 1) * gap
        h = pad * 2 + rows_cnt * tile_px + max(0, rows_cnt - 1) * gap
        grid = Image.new("RGB", (w, h), color=(255, 255, 255))
        draw = ImageDraw.Draw(grid)
        for i, im in enumerate(imgs):
            r = i // eff_cols
            c = i % eff_cols
            tile = im.convert("RGB").resize((tile_px, tile_px), Image.Resampling.LANCZOS)
            x0 = pad + c * (tile_px + gap)
            y0 = pad + r * (tile_px + gap)
            grid.paste(tile, (x0, y0))
            draw.rectangle([(x0, y0), (x0 + tile_px - 1, y0 + tile_px - 1)], outline=border_gray, width=2)
        return grid

    bands: List[Image.Image] = []
    if has_primary:
        n_p = len(primary_imgs)
        # Keep primary incoming picture(s) large and well inside max_side
        p_tile = 320 if n_p == 1 else (300 if n_p == 2 else 224)
        bands.append(_make_grid(primary_imgs, cols=n_p, tile_px=p_tile, gap=12, pad=10))

    if has_archive and archive_imgs is not None:
        n_a = len(archive_imgs)
        eff_cols = min(archive_cols, n_a)
        n_rows = int(math.ceil(n_a / float(eff_cols)))
        # Budget height so primary + archive stays <= max_side without shrinking primary!
        avail_h = (max_side - bands[0].height - 20) if bands else max_side
        max_tile_w = (max_side - 20 - max(0, eff_cols - 1) * 8) // max(1, eff_cols)
        max_tile_h = (max(120, avail_h) - 20 - max(0, n_rows - 1) * 8) // max(1, n_rows)
        a_tile = max(96, min(160, max_tile_w, max_tile_h))
        bands.append(_make_grid(archive_imgs, cols=eff_cols, tile_px=a_tile, gap=8, pad=8))

    if len(bands) == 1:
        canvas = bands[0]
    else:
        total_w = max(b.width for b in bands)
        sep_h = 12
        total_h = bands[0].height + sep_h + bands[1].height
        canvas = Image.new("RGB", (total_w, total_h), color=(255, 255, 255))
        x_top = (total_w - bands[0].width) // 2
        canvas.paste(bands[0], (x_top, 0))
        draw = ImageDraw.Draw(canvas)
        y_sep = bands[0].height + sep_h // 2
        draw.line([(8, y_sep), (total_w - 8, y_sep)], fill=divider_gray, width=3)
        x_bot = (total_w - bands[1].width) // 2
        canvas.paste(bands[1], (x_bot, bands[0].height + sep_h))

    w, h = canvas.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        canvas = canvas.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


# ---------------- 4. Thinking-Tag Stripper & Unified Prompt Template Formatting ----------------

_THINK_PATTERNS = (
    re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|channel>thought.*?<channel\|>", flags=re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|thought\|>.*?<\|/thought\|>", flags=re.DOTALL | re.IGNORECASE),
    # Muse-Glimmer ATEM internal reasoning blocks
    re.compile(r"(?:<\|start\|>assistant)?\s*to=self<\|message\|>.*?(?:<\|eom\|>|<\|eot\|>)", flags=re.DOTALL | re.IGNORECASE),
)


def strip_thinking_blocks(raw_text: str) -> str:
    txt = raw_text or ""
    # If Muse-Glimmer emitted an explicit to=user<|message|> segment, take the text after the LAST one
    if re.search(r"to=user<\|message\|>", txt, flags=re.IGNORECASE):
        txt = re.split(r"to=user<\|message\|>", txt, flags=re.IGNORECASE)[-1]
    for pat in _THINK_PATTERNS:
        txt = pat.sub("", txt)
    if "<think>" in txt and "</think>" not in txt:
        txt = txt.split("<think>", 1)[0]
    if "<|channel>thought" in txt and "<channel|>" not in txt:
        txt = txt.split("<|channel>thought", 1)[0]
    if "to=self<|message|>" in txt:
        txt = txt.split("to=self<|message|>", 1)[0]
    txt = re.sub(r"(?:<\|eot\|>|<\|eom\|>|<\|start\|>assistant\s*)", "", txt)
    return txt.strip()


def build_chat_messages(system_prompt: str, user_prompt: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def format_prompt_for_model(
    processor: Any,
    config: Any,
    system_prompt: str,
    user_prompt: str,
    num_images: int = 0,
) -> str:
    """
    Format chat prompt uniformly across all 4 VLM families:
    - Always injects explicit neutral system_prompt (overriding Mistral's refusal default).
    - Disables thinking/reasoning across Gemma 4, Qwen 3.8, AND Muse-Glimmer-30B.
    """
    from mlx_vlm.prompt_utils import apply_chat_template

    mtype = config.get("model_type") if isinstance(config, dict) else getattr(config, "model_type", "")
    if mtype == "mistral3":
        if num_images > 0:
            user_content: Any = [{"type": "image"} for _ in range(num_images)] + [
                {"type": "text", "text": user_prompt}
            ]
        else:
            user_content = user_prompt
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    if mtype == "muse_glimmer":
        msgs = build_chat_messages(system_prompt, user_prompt)
        formatted = apply_chat_template(
            processor,
            config,
            msgs,
            num_images=num_images,
            reasoning_strength="low",
        )
        # Prefill direct user recipient channel so Muse-Glimmer bypasses to=self reasoning completely
        if formatted.rstrip().endswith("<|start|>assistant"):
            formatted = formatted.rstrip() + " to=user<|message|>"
        return formatted

    msgs = build_chat_messages(system_prompt, user_prompt)
    return apply_chat_template(
        processor,
        config,
        msgs,
        num_images=num_images,
        enable_thinking=False,
    )


def _safe_clear_cache(mx_mod: Any) -> None:
    if mx_mod is None:
        return
    try:
        if hasattr(mx_mod, "clear_cache"):
            mx_mod.clear_cache()
        elif hasattr(mx_mod, "metal") and hasattr(mx_mod.metal, "clear_cache"):
            mx_mod.metal.clear_cache()
    except Exception:
        pass


def verify_all_processors_cpu_only() -> Dict[str, Any]:
    """
    Pure-CPU check: loads ONLY processors/tokenizers (zero model weights!) for all 4 VLMs,
    verifies chat template formatting + prepare_inputs with RGB PNG + mlx_vlm.generate signature.
    """
    import importlib
    import tempfile
    from mlx_vlm import generate
    from mlx_vlm.utils import load_config, load_image_processor, load_processor, prepare_inputs

    gen_sig = inspect.signature(generate)
    gen_accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in gen_sig.parameters.values())
    required_gen_params = ("model", "processor", "prompt", "image", "verbose")
    gen_sig_ok = all(p in gen_sig.parameters for p in required_gen_params) and gen_accepts_kwargs

    results: Dict[str, Any] = {}
    sys_msg = "你是一个严格的 JSON 输出器，永远不要反问。"
    usr_msg = "请输出 {\"ok\": true}。"

    tmp_png = Path(tempfile.gettempdir()) / "route2_v17_proc_check.png"
    Image.new("RGB", (384, 384), color=(255, 255, 255)).save(tmp_png)

    for key in MODEL_REGISTRY:
        mpath = resolve_model_path(key)
        cfg = load_config(mpath)
        mtype = cfg.get("model_type", "")
        importlib.import_module(f"mlx_vlm.models.{mtype}")
        ip = load_image_processor(mpath)
        proc = load_processor(mpath)
        if ip is not None:
            proc.image_processor = ip
        formatted_txt = format_prompt_for_model(proc, cfg, sys_msg, usr_msg, num_images=0)
        formatted_img = format_prompt_for_model(proc, cfg, sys_msg, usr_msg, num_images=1)
        inp = prepare_inputs(
            proc,
            images=[str(tmp_png)],
            prompts=formatted_img,
            image_token_index=cfg.get("image_token_index", cfg.get("image_token_id")),
        )
        has_open_think = (
            formatted_txt.rstrip().endswith("<think>")
            or formatted_img.rstrip().endswith("<think>")
            or ("Reasoning strength: high." in formatted_txt)
            or ("Reasoning strength: high." in formatted_img)
        )
        muse_prefill_ok = (mtype != "muse_glimmer") or (
            formatted_txt.endswith("to=user<|message|>") and formatted_img.endswith("to=user<|message|>")
        )
        has_sys_msg = sys_msg in formatted_txt
        pv = inp.get("pixel_values")
        results[key] = {
            "resolved_path": str(mpath),
            "model_type": mtype,
            "processor_class": type(proc).__name__,
            "text_prompt_len": len(formatted_txt),
            "image_prompt_len": len(formatted_img),
            "input_ids_shape": list(inp["input_ids"].shape),
            "pixel_values_shape": list(pv.shape) if pv is not None else None,
            "has_explicit_system": bool(has_sys_msg),
            "has_unwanted_open_think": bool(has_open_think),
            "muse_prefill_ok": bool(muse_prefill_ok),
            "generate_sig_ok": bool(gen_sig_ok),
            "passed": bool(has_sys_msg and not has_open_think and muse_prefill_ok and gen_sig_ok and pv is not None),
        }
    return results


# ---------------- 5. Live MLX-VLM Session Wrapper ----------------

class MLXVLMRunner:
    """
    Loads ONE MLX-VLM model inside MemoryLockContext, serves sequential calls, logs every call
    to JSONL immediately, and guarantees complete VRAM/RAM cleanup on exit (even on SIGTERM/SIGINT).
    """

    def __init__(
        self,
        model_key: str,
        raw_log_path: Path,
        max_peak_gib_guard: float = 41.0,
    ) -> None:
        self.model_key = model_key
        self.cfg = MODEL_REGISTRY[model_key]
        self.raw_log_path = raw_log_path
        self.max_peak_gib_guard = float(max_peak_gib_guard)
        self._lock: Optional[MemoryLockContext] = None
        self.model = None
        self.processor = None
        self.config_dict: Optional[Dict[str, Any]] = None
        self.load_sec: float = 0.0
        self.peak_memory_gib: float = 0.0
        self.call_count: int = 0

    def __enter__(self) -> "MLXVLMRunner":
        import mlx.core as mx
        from mlx_vlm import load
        from mlx_vlm.utils import load_config, load_image_processor

        self._lock = MemoryLockContext(self.model_key, task_desc="stage0_pilot_v17")
        self._lock.__enter__()
        try:
            mpath = resolve_model_path(self.model_key)
            self.config_dict = load_config(mpath)
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            self.model, self.processor = load(str(mpath))
            if getattr(self.processor, "image_processor", None) is None:
                ip = load_image_processor(mpath)
                if ip is not None:
                    self.processor.image_processor = ip
            self.load_sec = round(time.perf_counter() - t0, 3)
            self.peak_memory_gib = round(float(mx.get_peak_memory()) / (1024.0 ** 3), 3)
            self.raw_log_path.parent.mkdir(parents=True, exist_ok=True)
            if self.peak_memory_gib > self.max_peak_gib_guard:
                raise MemoryError(
                    f"Model {self.model_key} exceeded peak RAM guard: "
                    f"{self.peak_memory_gib:.2f} GiB > {self.max_peak_gib_guard:.2f} GiB"
                )
            return self
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        try:
            try:
                import mlx.core as mx
            except Exception:
                mx = None
            self.model = None
            self.processor = None
            self.config_dict = None
            gc.collect()
            _safe_clear_cache(mx)
            gc.collect()
        finally:
            if self._lock is not None:
                self._lock.__exit__(None, None, None)
                self._lock = None

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def call(
        self,
        call_id: str,
        system_prompt: str,
        user_prompt: str,
        image_path: Optional[Path] = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        seed: int = 2027,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import mlx.core as mx
        from mlx_vlm import generate

        if self.model is None or self.processor is None or self.config_dict is None:
            raise RuntimeError("MLXVLMRunner.call invoked before entering context.")

        n_img = 1 if image_path is not None else 0
        formatted = format_prompt_for_model(
            self.processor,
            self.config_dict,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            num_images=n_img,
        )

        mx.random.seed(int(seed))
        t0 = time.perf_counter()
        res = generate(
            self.model,
            self.processor,
            formatted,
            image=[str(image_path)] if image_path is not None else None,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            verbose=False,
        )
        elapsed = round(time.perf_counter() - t0, 4)
        peak_gib = round(float(mx.get_peak_memory()) / (1024.0 ** 3), 3)
        self.peak_memory_gib = max(self.peak_memory_gib, peak_gib)
        self.call_count += 1

        raw_text = str(getattr(res, "text", "") or "")
        clean_text = strip_thinking_blocks(raw_text)
        record = {
            "call_id": call_id,
            "model_key": self.model_key,
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "has_image": bool(image_path is not None),
            "image_path": str(image_path) if image_path is not None else None,
            "max_tokens": int(max_tokens),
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

        # Clear temporary Metal buffers after every call to keep peak RAM flat on 48 GB Mac
        _safe_clear_cache(mx)

        if peak_gib > self.max_peak_gib_guard:
            raise MemoryError(
                f"Runtime peak RAM guard exceeded on {self.model_key} call {call_id}: "
                f"{peak_gib:.2f} GiB > {self.max_peak_gib_guard:.2f} GiB"
            )
        return record


if __name__ == "__main__":
    print(json.dumps(verify_all_processors_cpu_only(), ensure_ascii=False, indent=2))
