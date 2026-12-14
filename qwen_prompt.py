"""Magic prompt through the local Qwen server (strata-gsq) instead of the LoRA on Ideogram's own encoder.

It sends the upstream system prompts written for general LLMs, so nothing leaves this machine.
"""
import json
import os

import requests
from ideogram4.caption_verifier import CaptionVerifier
from ideogram4.magic_prompt import (IMAGE_TO_IMAGE_SYSTEM_PROMPT_FILE, TEXT_TO_IMAGE_SYSTEM_PROMPT_FILE,
                                    _strip_code_fences, build_image_to_image_messages, build_messages,
                                    extract_instruction_caption, strip_aspect_ratio_and_bboxes)

URL = os.environ.get("IDEOGRAM_PROMPT_URL", "http://127.0.0.1:18451/v1")


def available() -> bool:
    try:
        return bool(URL) and requests.get(URL + "/models", timeout=2).ok
    except requests.RequestException:
        return False


def expand(prompt: str, aspect: str, refs: list, seed: int) -> str:
    messages = (build_image_to_image_messages(IMAGE_TO_IMAGE_SYSTEM_PROMPT_FILE, prompt, refs) if refs
                else build_messages(TEXT_TO_IMAGE_SYSTEM_PROMPT_FILE, prompt, aspect))
    r = requests.post(URL + "/chat/completions", timeout=180, json={
        "messages": messages, "max_tokens": 4096, "temperature": 0.7, "seed": seed, "reasoning_effort": "none"})
    r.raise_for_status()
    text = _strip_code_fences(r.json()["choices"][0]["message"]["content"])
    caption = extract_instruction_caption(text) if refs else strip_aspect_ratio_and_bboxes(text)
    issues = CaptionVerifier().verify_raw(caption)
    if any("required" in i.lower() or "missing" in i.lower() for i in issues):
        raise ValueError(f"caption is incomplete: {issues}")
    return caption
