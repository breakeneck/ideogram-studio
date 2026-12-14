"""Ideogram 4.6 dev (fp8) on one GPU: model loading, magic prompt, generation."""
import os
import random
import threading
import time

os.environ.setdefault("HF_HOME", "/home/server/ai/models/hf-cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # weights are already downloaded

import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageFilter, ImageOps

from ideogram4 import (Ideogram4_6Pipeline, Ideogram4_6PipelineConfig, Qwen3VlLoraMagicPrompt,
                       aspect_ratio_from_size, resolve_lora_dir)

import lowmem
import qwen_prompt

WEIGHTS = os.environ.get("IDEOGRAM_WEIGHTS", "ideogram-ai/Ideogram-4.6-dev-fp8")
MAX_PIXELS = 4096 * 4096
# Photos are capped here unless 4K is asked for: an edit comes back at the photo's size, and 4K takes many minutes.
EDIT_PIXELS = 2048 * 2048
MAX_REF_PIXELS = 20480 * 32 * 32  # token budget shared by all reference images

state = {"status": "loading", "error": "", "waiting": 0}
_lock = threading.Lock()  # one GPU job at a time; the magic-prompt adapter is not thread-safe
_pipe = _magic = None


def load():
    global _pipe, _magic
    try:
        # a local directory: the tokenizer loader cannot resolve a gated repo id while offline
        weights = WEIGHTS if os.path.isdir(WEIGHTS) else snapshot_download(WEIGHTS, local_files_only=True)
        config = Ideogram4_6PipelineConfig(weights_repo=weights)
        _pipe = Ideogram4_6Pipeline.from_pretrained(config=config, device="cuda", dtype=torch.bfloat16)
        _magic = Qwen3VlLoraMagicPrompt.from_pipeline(_pipe, resolve_lora_dir(weights), seed=0)
        lowmem.install(_pipe)
        state["status"] = "ready"
    except Exception as e:
        state.update(status="error", error=f"{type(e).__name__}: {e}")
        raise


def prepare_ref(im: Image.Image, share: int = 1, max_pixels: int = EDIT_PIXELS) -> Image.Image:
    """Bring a photo into the sizes the model accepts (256..4096^2, aspect <= 6:1)."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    if max(w, h) > 6 * min(w, h):
        raise ValueError("Співвідношення сторін фото більше ніж 6:1, обріжте його.")
    scale = min(1.0, (min(max_pixels, MAX_REF_PIXELS // share) / (w * h)) ** 0.5)
    scale = max(scale, 256 / min(w, h))
    if scale != 1.0:
        im = im.resize((max(256, round(w * scale)), max(256, round(h * scale))), Image.LANCZOS)
    return im


def size_for(aspect: str, resolution: str) -> tuple[int, int]:
    """Aspect "W:H" + 1K/2K/4K -> width, height (multiples of 16)."""
    a, b = (int(x) for x in (aspect if ":" in aspect else "1:1").split(":"))
    area = {"1K": 1024, "2K": 2048, "4K": 4096}.get(resolution, 1024) ** 2
    w = int((area * a / b) ** 0.5) // 16 * 16
    h = int((area * b / a) ** 0.5) // 16 * 16
    return max(256, w), max(256, h)


def _expand(prompt: str, aspect: str, refs: list, seed: int) -> str:
    if qwen_prompt.available():
        for i in range(2):
            try:
                return qwen_prompt.expand(prompt, aspect, refs, seed + i)
            except Exception as e:
                print(f"qwen magic prompt failed: {type(e).__name__}: {e}", flush=True)
    # Qwen is off or failed: the slower LoRA on Ideogram's own encoder
    with lowmem.fast_text_encoder(_pipe):
        return _sample_caption(prompt, aspect, refs, seed)


def _sample_caption(prompt: str, aspect: str, refs: list, seed: int) -> str:
    last = None
    for i in range(3):  # sampled output can be invalid JSON: retry with another seed
        _magic.seed = seed + i
        try:
            return _magic.expand(prompt, aspect_ratio=aspect, reference_images=refs or None)
        except Exception as e:
            if isinstance(e, torch.cuda.OutOfMemoryError):
                raise
            last = e
    raise ValueError(f"Не вдалося розгорнути промпт ({last}). Вимкніть «Покращення промпту».")


def composite(original: Image.Image, edited: Image.Image, mask: Image.Image) -> Image.Image:
    """Keep original pixels outside the mask, take the model's pixels inside it."""
    edit = edited.convert("RGB").resize(original.size, Image.LANCZOS)
    m = mask.convert("L").resize(original.size, Image.LANCZOS).point(lambda v: 255 if v > 127 else 0)
    return Image.composite(edit, original, m.filter(ImageFilter.GaussianBlur(3)))


class _Job:
    def __enter__(self):
        if state["status"] != "ready":
            raise ValueError("Модель ще завантажується, зачекайте хвилину." if state["status"] == "loading"
                             else "Модель не завантажилась: " + state["error"])
        state["waiting"] += 1
        _lock.acquire()

    def __exit__(self, *exc):
        state["waiting"] -= 1
        _lock.release()
        torch.cuda.empty_cache()


def expand(prompt: str, refs: list, aspect: str, seed: int | None) -> str:
    with _Job():
        return _expand(prompt, aspect, refs, seed if seed is not None else random.randrange(2**31))


def generate(prompt: str, refs: list, *, width, height, steps: int, seed: int | None, count: int,
             magic: bool, snapback: bool):
    """Returns ([(image, seed, secs)], the prompt the image model actually got)."""
    with _Job():
        base = seed if seed is not None else random.randrange(2**31)
        if magic:
            if width:
                aspect = aspect_ratio_from_size(width, height)
            else:
                aspect = "1:1"
            prompt = _expand(prompt, aspect, refs, base)
        out = []
        for i in range(count):
            t0 = time.time()
            image = _pipe(prompt, reference_images=[refs], width=width, height=height, num_steps=steps,
                          seed=base + i, raise_on_caption_issues=False, snapback=snapback)[0]
            out.append((image, base + i, round(time.time() - t0, 1)))
        return out, prompt


def gpu_info() -> str:
    if not torch.cuda.is_available():
        return ""
    free, total = torch.cuda.mem_get_info()
    return f"{(total - free) / 2**30:.1f}/{total / 2**30:.0f} GB"
