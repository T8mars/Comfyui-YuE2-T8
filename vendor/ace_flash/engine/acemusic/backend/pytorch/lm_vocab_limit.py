"""Text-vocabulary limit for the Flash ABC stage on vLLM's Model Runner V2.

The stage protocol restricts the ABC stage to text tokens (ids below
``<|endoftext|>``'s id, about 248k ids). On the V1 runner this was
``SamplingParams(allowed_token_ids=range(limit))``; Model Runner V2 caps
``allowed_token_ids`` at 1024 ids (``MAX_NUM_ALLOWED_TOKEN_IDS``), so the same
restriction is a custom V2 logits processor: a request opts in with
``extra_args={"ace_vocab_limit": limit}`` and every logit at id >= limit is set
to -inf. Masked tokens get zero probability either way, so the sampled
distribution is the same as with ``allowed_token_ids``.

Import-light, as the V2 interface requires (the frontend imports it too).
"""

from __future__ import annotations

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

KEY = "ace_vocab_limit"


def requested_limit(sampling_params) -> int:
    value = (sampling_params.extra_args or {}).get(KEY, 0)
    return int(value or 0)


class TextVocabLimit(LogitsProcessor):
    """Mask logits at ids >= the request's ``ace_vocab_limit`` (0 = off)."""

    def __init__(self, vllm_config, req_states):
        import numpy as np
        import torch

        self.device = req_states.device
        self.host = np.zeros(req_states.max_num_reqs, dtype=np.int64)
        self.limits = torch.zeros(req_states.max_num_reqs, dtype=torch.int64, device=self.device)
        self.dirty = False

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        if requested_limit(sampling_params) < 0:
            raise ValueError(f"{KEY} must be a positive token id limit")

    def add_request(self, req_idx: int, sampling_params) -> bool:
        limit = requested_limit(sampling_params)
        self.host[req_idx] = limit
        self.dirty = True
        return limit > 0

    def apply_staged_writes(self) -> None:
        import torch

        if self.dirty:
            self.limits.copy_(torch.from_numpy(self.host), non_blocking=False)
            self.dirty = False

    def apply(self, logits, ctx):
        import torch

        if not self.host[ctx.idx_mapping_np].any():
            return logits
        # One logits row per draft token under speculative decoding.
        limits = self.limits[ctx.expanded_idx_mapping]
        columns = torch.arange(logits.shape[-1], device=logits.device)
        mask = (limits[:, None] > 0) & (columns[None, :] >= limits[:, None])
        logits.masked_fill_(mask, float("-inf"))
        return logits
