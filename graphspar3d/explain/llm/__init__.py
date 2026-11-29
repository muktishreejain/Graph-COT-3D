"""LLM integration for final answer synthesis."""

from graphspar3d.explain.llm.answer_generator import generate_final_answer
from graphspar3d.explain.llm.prompt_builder import build_prompt

__all__ = ["generate_final_answer", "build_prompt", "QwenAdapter"]

try:
    from graphspar3d.explain.llm.qwen_adapter import QwenAdapter
except ImportError:
    QwenAdapter = None  # type: ignore
