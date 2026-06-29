"""LLM integration for final answer synthesis."""

from llm.answer_generator import generate_final_answer
from llm.prompt_builder import build_prompt

__all__ = ["generate_final_answer", "build_prompt", "QwenAdapter"]

try:
    from llm.qwen_adapter import QwenAdapter
except ImportError:
    QwenAdapter = None  # type: ignore
