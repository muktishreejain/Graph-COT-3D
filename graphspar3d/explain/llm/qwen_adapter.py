"""Qwen2.5-VL adapter for final answer generation."""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def _resolve_qwen_model_class():
    """Pick the correct HF class for Qwen2.5-VL checkpoints."""
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration
        return Qwen2_5_VLForConditionalGeneration
    except ImportError:
        from transformers import Qwen2VLForConditionalGeneration
        return Qwen2VLForConditionalGeneration


class QwenAdapter:
    """
    Optional Qwen2.5-VL-3B wrapper.

    Falls back to template-based answer when model unavailable.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        local_path: str | None = None,
        device: str = "cuda",
        load_on_init: bool = False,
    ):
        self.model_id = model_id
        self.local_path = local_path
        self.device = device
        self._model = None
        self._processor = None
        self._available = False
        self._last_error: Optional[str] = None
        if load_on_init:
            self.load_model()

    def load_model(self) -> bool:
        from graphspar3d.utils.model_load_tracker import record_model_load
        record_model_load("Qwen")
        try:
            from transformers import AutoProcessor
            import torch
            from pathlib import Path

            load_source = self.local_path or self.model_id
            local_only = bool(self.local_path and Path(self.local_path).exists())
            ModelClass = _resolve_qwen_model_class()

            self._processor = AutoProcessor.from_pretrained(
                load_source, trust_remote_code=True, local_files_only=local_only,
            )
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            if self.device.startswith("cuda"):
                # Keep the full model on GPU 0 — device_map="auto" offloads to CPU and
                # makes text-only verification extremely slow (~minutes per call).
                self._model = ModelClass.from_pretrained(
                    load_source,
                    torch_dtype=dtype,
                    device_map={"": 0},
                    trust_remote_code=True,
                    local_files_only=local_only,
                )
            else:
                self._model = ModelClass.from_pretrained(
                    load_source,
                    torch_dtype=dtype,
                    trust_remote_code=True,
                    local_files_only=local_only,
                )
                self._model = self._model.to(self.device)
            self._model.eval()
            self._available = True
            self._last_error = None
            logger.info("Loaded Qwen model from %s", load_source)
            return True
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("Qwen model unavailable (%s) — using template fallback.", exc)
            self._available = False
            return False

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        if not self._available:
            return ""
        try:
            import torch

            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = self._processor(text=[text], return_tensors="pt", padding=True)
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            new_tokens = out[0][prompt_len:]
            response = self._processor.decode(new_tokens, skip_special_tokens=True).strip()
            return response
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("Qwen generation failed: %s", exc)
            return ""
