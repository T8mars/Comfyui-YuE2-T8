"""The DSpark draft model: a small block of attention layers over the target's hidden taps.

A round of speculative decoding asks one question: given the target's internal state up to the
last committed token, which tokens come next, and how sure is the draft of each? DSpark answers
it with eight parallel queries — an anchor (the last committed token) followed by mask slots —
so one forward pass proposes a whole block, and a cheap Markov head chained across the block
supplies the left-to-right signal that a diffusion block otherwise loses.

What the checkpoint gives us, and what it means:

* ``fc.weight`` maps the concatenation of the target's five tapped hidden states (5 x 2048) to
  one 2048-row vector per position, and ``hidden_norm`` normalizes it. That is the draft's view
  of the prompt: the draft never sees the prompt's token embeddings, only these features.
* Five full-attention layers own that view in a key/value cache of their own. They are fed by
  ``nanovllm.runner.prefill``/``extend`` through the target's taps, appended round by round.
* ``markov_head.markov_w1`` embeds the token before a block slot into 256 rows and
  ``markov_w2`` projects that back onto the vocabulary; the sum biases the slot's logits. The
  chain is per slot, so slot ``i`` is conditioned on the token chosen at slot ``i - 1``.
* ``embed_tokens`` and ``lm_head`` are copies of the target's tied table (``lm_reduce_drafter.py``
  checks that), so this class reads the target's embedding and the caller's scored rows instead
  of holding 2 GiB of duplicates.

The block is deliberately not causal: every slot reads the features and the anchor only, and
the Markov chain is what orders the slots. That is what makes one forward pass propose eight
tokens. Verification then decides how many of them the target would have written itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Qwen35MLP, Qwen35RMSNorm, RotaryEmbedding, apply_rope, head_dim_of

# The draft reads the target's residual stream at these layers; the checkpoint names them.
DEFAULT_TAPS = (1, 8, 15, 22, 29)
DEFAULT_CONTEXT = 24576


class DraftAttention(nn.Module):
    """Qwen3 attention without the gate: eight query heads over two key/value heads."""

    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = head_dim_of(config)
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(width, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, width, bias=False)
        self.q_norm = Qwen35RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen35RMSNorm(self.head_dim, config.rms_norm_eps)

    def project(self, hidden, cos, sin):
        """``[rows, width]`` -> rotated queries and keys plus values, each ``[rows, heads, dim]``."""
        rows = hidden.shape[0]
        query = self.q_norm(self.q_proj(hidden).view(rows, self.heads, self.head_dim))
        key = self.k_norm(self.k_proj(hidden).view(rows, self.kv_heads, self.head_dim))
        query = apply_rope(query.transpose(0, 1).unsqueeze(0), cos, sin)[0].transpose(0, 1)
        key = apply_rope(key.transpose(0, 1).unsqueeze(0), cos, sin)[0].transpose(0, 1)
        value = self.v_proj(hidden).view(rows, self.kv_heads, self.head_dim)
        return query, key, value

    def forward(self, hidden, cos, sin, cache, context):
        """``hidden`` is the block; ``cache`` holds the projected features up to ``context``.

        Every block slot reads the whole feature window plus the anchor's own key — the block
        shares the first query's mask row, which is why no causal mask is needed here.
        """
        rows = hidden.shape[0]
        query, key, value = self.project(self.input_layernorm(hidden), cos, sin)
        keys = torch.cat((cache[0][:context], key[:1]), dim=0)
        values = torch.cat((cache[1][:context], value[:1]), dim=0)
        fused = F.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0),
            keys.transpose(0, 1).unsqueeze(0),
            values.transpose(0, 1).unsqueeze(0),
            enable_gqa=True,
            scale=self.scale,
        )
        hidden = hidden + self.o_proj(fused[0].transpose(0, 1).reshape(rows, -1))
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class DraftLayer(DraftAttention):
    """One draft layer: the attention above plus the checkpoint's pre-norm placement."""

    def __init__(self, config):
        super().__init__(config)
        self.input_layernorm = Qwen35RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen35RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = Qwen35MLP(config.hidden_size, config.intermediate_size)


class DSparkDrafter:
    """The loaded draft model and the key/value cache of the target features it reads.

    ``embed`` and ``head`` belong to the target: the checkpoint's ``embed_tokens``/``lm_head``
    are byte-identical copies of the released tied table, and ``lm_reduce_drafter.py`` fails
    when they are not. ``rows`` maps the scored vocabulary back to rows of the head, which is
    how the music stage scores 32 801 rows instead of 280 845.
    """

    def __init__(self, directory, *, embed, head, rows=None, device, dtype, context=DEFAULT_CONTEXT, count=None):
        directory = Path(directory)
        from safetensors.torch import load_file

        saved = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        config = SimpleNamespace(**saved)
        self.config = saved
        self.device, self.dtype = device, dtype
        self.taps = tuple(saved.get("target_layer_ids") or DEFAULT_TAPS)
        self.mask_token_id = int(saved["mask_token_id"])
        self.block_size = int(saved.get("block_size", 8))
        self.count = self.block_size if count is None else min(int(count), self.block_size)
        self.width = int(config.hidden_size)
        self.markov_rank = int(saved.get("markov_rank", 256))
        self.theta = float((saved.get("rope_parameters") or {}).get("rope_theta", 10000000.0))
        self.embed = embed
        self.head = head
        self.rows = rows
        table = load_file(str(directory / "model.safetensors"))
        self._load(table, config, device, dtype)
        del table
        self.table = RotaryEmbedding(head_dim_of(config), head_dim_of(config), context, self.theta, dtype, device)
        self.cache = [
            (
                torch.zeros(context, self.layers[0].kv_heads, self.layers[0].head_dim, dtype=dtype, device=device),
                torch.zeros(context, self.layers[0].kv_heads, self.layers[0].head_dim, dtype=dtype, device=device),
            )
            for _ in self.layers
        ]
        self.context = 0

    # ------------------------------------------------------------------ loading

    def _load(self, table, config, device, dtype):
        """Read the checkpoint into modules with the names the release uses."""
        self.fc = nn.Linear(table["fc.weight"].shape[1], table["fc.weight"].shape[0], bias=False)
        with torch.no_grad():
            self.fc.weight.copy_(table["fc.weight"])
        self.hidden_norm = Qwen35RMSNorm(self.width, config.rms_norm_eps)
        with torch.no_grad():
            self.hidden_norm.weight.copy_(table["hidden_norm.weight"])
        self.norm = Qwen35RMSNorm(self.width, config.rms_norm_eps)
        with torch.no_grad():
            self.norm.weight.copy_(table["norm.weight"])
        self.layers = nn.ModuleList()
        index = 0
        while f"layers.{index}.input_layernorm.weight" in table:
            self.layers.append(DraftLayer(config))
            index += 1
        if not self.layers:
            raise ValueError("the DSpark drafter has no layers")
        for index, layer in enumerate(self.layers):
            prefix = f"layers.{index}."
            for name, module in (
                ("input_layernorm", layer.input_layernorm),
                ("post_attention_layernorm", layer.post_attention_layernorm),
                ("self_attn.q_norm", layer.q_norm),
                ("self_attn.k_norm", layer.k_norm),
            ):
                with torch.no_grad():
                    module.weight.copy_(table[prefix + name + ".weight"])
            for name, linear in (
                ("self_attn.q_proj", layer.q_proj),
                ("self_attn.k_proj", layer.k_proj),
                ("self_attn.v_proj", layer.v_proj),
                ("self_attn.o_proj", layer.o_proj),
                ("mlp.gate_proj", layer.mlp.gate_proj),
                ("mlp.up_proj", layer.mlp.up_proj),
                ("mlp.down_proj", layer.mlp.down_proj),
            ):
                with torch.no_grad():
                    linear.weight.copy_(table[prefix + name + ".weight"])
        markov_w1 = table["markov_head.markov_w1.weight"]
        markov_w2 = table["markov_head.markov_w2.weight"]
        if self.rows is not None:
            # The bias only ever needs the scored rows; keeping them is 16 MiB instead of 144.
            markov_w2 = markov_w2[self.rows.cpu()]
        self.markov_w1 = markov_w1.to(device=device, dtype=dtype).contiguous()
        self.markov_w2 = markov_w2.to(device=device, dtype=dtype).contiguous()
        self.to(device=device, dtype=dtype)

    def to(self, *, device, dtype):
        self.fc.to(device=device, dtype=dtype)
        self.hidden_norm.to(device=device, dtype=dtype)
        self.norm.to(device=device, dtype=dtype)
        self.layers.to(device=device, dtype=dtype)
        return self

    def release(self):
        """Drop the weights and the cache; the caller is done with this draft model."""
        self.layers = None
        self.cache = None
        self.markov_w1 = self.markov_w2 = None
        self.head = self.embed = None

    # ------------------------------------------------------------------ context

    def reset(self):
        """Forget the features of a finished stage; the buffers stay where they are."""
        self.context = 0

    @torch.inference_mode()
    def append(self, taps):
        """Write the features of ``taps`` (``[positions, 5 * width]``) into every layer's cache.

        ``taps`` holds the target's hidden states at the checkpoint's tap layers, concatenated
        in that order. Only the newly committed positions are passed, so a round pays for the
        tokens it accepted and no more.
        """
        features = taps.to(self.dtype)
        if features.shape[-1] != self.fc.in_features:
            raise ValueError(
                f"the drafter reads {self.fc.in_features} columns of features, the target reported {features.shape[-1]}"
            )
        rows = features.shape[0]
        hidden = self.hidden_norm(F.linear(features, self.fc.weight))
        positions = torch.arange(self.context, self.context + rows, dtype=torch.int64, device=hidden.device)
        cos, sin = self.table(positions)
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
        for layer, (keys, values) in zip(self.layers, self.cache):
            _, key, value = layer.project(layer.input_layernorm(hidden), cos, sin)
            keys[self.context : self.context + rows] = key
            values[self.context : self.context + rows] = value
        self.context += rows

    # ------------------------------------------------------------------ drafting

    @torch.inference_mode()
    def token_of(self, choice):
        """The token id a scored row stands for (the same row without a stage vocabulary)."""
        return choice if self.rows is None else self.rows[choice]

    @torch.inference_mode()
    def draft(self, anchor, choose, count=None):
        """Propose ``count`` tokens after ``anchor``; ``choose`` picks from each slot's logits.

        ``choose(logits)`` returns ``(row, probabilities)``: the row of the scored vocabulary the
        slot proposes and the distribution it drew it from. Returns ``(tokens, rows, choices)``
        with ``tokens`` in the target's id space and the other two in the scored rows, because
        the Markov chain feeds token ids back in while the accept test compares rows.
        """
        count = self.count if count is None else int(count)
        block = torch.full((count,), self.mask_token_id, dtype=torch.int64, device=self.embed.weight.device)
        block[0] = anchor
        hidden = self.hidden_norm(self.embed(block).to(self.dtype))
        positions = torch.arange(self.context, self.context + count, dtype=torch.int64, device=hidden.device)
        cos, sin = self.table(positions)
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
        for layer, cache in zip(self.layers, self.cache):
            hidden = layer(hidden, cos, sin, cache, self.context)
        hidden = self.norm(hidden)
        # One projection for the whole block: every slot reads the same 32 770 rows, so the head
        # is a single multiply and the chain below only adds a bias and draws a token.
        logits = F.linear(hidden, self.head)
        previous = torch.as_tensor(anchor, dtype=torch.int64, device=hidden.device)
        tokens, rows, choices = [], [], []
        for index in range(count):
            bias = self.markov_w2 @ self.markov_w1[previous]
            choice, probabilities = choose(logits[index] + bias)
            token = self.token_of(choice)
            rows.append(int(choice))
            tokens.append(int(token))
            choices.append(probabilities)
            previous = token.reshape(()).to(torch.int64)
        return tokens, rows, choices
