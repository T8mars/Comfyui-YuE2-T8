"""A single-sequence Qwen3.5 runner with a captured HIP decode graph.

The pieces live next to this file: `layers.py` (norms, MLP, rotary), `state.py` (fixed
address KV and recurrent caches), `attention.py` (AOTriton prefill, Triton decode),
`gdn.py` (the gated delta rule), `model.py` (the Flash loop and its loader) and
`runner.py` (graph capture and the token step). Start at `runner.py`.
"""

from .runner import NanoVLLMRunner

__all__ = ["NanoVLLMRunner"]
