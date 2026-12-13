"""The Flash loop over 24 physical Qwen3.5 layers, with two core visits and an injection.

The checkpoint is the released Qwen3.5-2B text tower. `models/lm/loop/config.json` says
``depth = 2``, which turns the 24 physical layers into 32 visits: ``0..7``, then ``8..15``
twice, then ``16..23``. Only the second core visit repeats weights; each visit still needs its
own KV rows or recurrent state, so the caches are indexed by visit rather than by layer.

At the two core entries the model rewrites the residual stream before the layer runs, using
the learned ``projection``, ``scale`` and ``decay`` of ``models/lm/loop/weights.safetensors``
and the ``initial_state`` table indexed by *position*:

    first entry:  write = linear(hidden, projection) * scale
                  hidden = initial_state[position] * decay + write
    second entry: hidden = hidden * decay + write

This is the arithmetic of `lm_transformers.py`'s ``Boundary`` and of the vLLM adapters in
`lm_loop.py` / `lm_loop_rocm.py`. The released checkpoint ships no ``initial_state`` table,
so the reference builds it from seed 42 as ``randn(context, width) / sqrt(width)``; the same
seeded table is built here so both runtimes start from the same state.
"""

import json
import math
import re
from pathlib import Path

from ....lm.loop_config import loop_depth, ortho_epsilon
from ..loop_boundary import inject

import torch
import torch.nn.functional as F
from torch import nn

from .attention import decode_attention, decode_mode, extend_attention, masked_decode_attention, prefill_context
from .gdn import NativeGatedDeltaNet
from .layers import (
    Qwen35MLP,
    Qwen35RMSNorm,
    RotaryEmbedding,
    default_rope_theta,
    fuse,
    head_dim_of,
    qk_norm_rope_gate,
    rotary_dim,
)
from .state import DEFAULT_CONTEXT

# Tensor suffixes a quantized checkpoint stores instead of ``.weight``.
PACKED_SUFFIXES = ("weight_packed", "weight_scale", "weight_zero_point", "weight_shape", "weight_g_idx", "input_scale")


def logical_layout(depth):
    """Physical layer behind each logical visit: ``0..7, 8..15 x depth, 16..23``."""
    return (*range(8), *(tuple(range(8, 16)) * depth), *range(16, 24))


class LoopInjection(nn.Module):
    """The learned boundary of the loop: projection, step width, decay and the start table."""

    def __init__(self, directory, width, context, dtype):
        super().__init__()
        directory = Path(directory)
        self.ortho_eps = ortho_epsilon(directory)
        weights = directory / "weights.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"the loop's injection weights are missing: {weights}")
        from safetensors.torch import load_file

        saved = load_file(str(weights))
        if set(saved) != {"projection.weight", "log_a", "dt_bias"}:
            raise ValueError(f"unexpected Flash injection names in {weights}: {sorted(saved)}")
        projection, log_a, dt_bias = (saved[name] for name in ("projection.weight", "log_a", "dt_bias"))
        if projection.shape != (width, width) or log_a.shape != (width,) or dt_bias.shape != (width,):
            raise ValueError("the Flash injection dimensions differ from the decoder")
        if not all(torch.isfinite(value).all() for value in saved.values()):
            raise ValueError("the saved Flash injection contains nonfinite weights")
        step = F.softplus(dt_bias.float())
        self.register_buffer("projection", projection.to(dtype).contiguous(), persistent=False)
        self.register_buffer("scale", step.to(dtype), persistent=False)
        self.register_buffer("decay", torch.exp(-step * log_a.float().exp()).to(dtype), persistent=False)

        table = directory / "initial_state.safetensors"
        if table.is_file():
            from safetensors.torch import load_file as load_state

            initial = load_state(str(table))["initial_state"]
        else:
            generator = torch.Generator(device="cpu").manual_seed(42)
            initial = torch.randn(context, width, generator=generator) / math.sqrt(width)
        if initial.shape != (context, width):
            raise ValueError(f"the initial loop state must be ({context}, {width}), not {tuple(initial.shape)}")
        self.register_buffer("initial_state", initial.to(dtype).contiguous(), persistent=False)


class FullAttention(nn.Module):
    """Qwen3.5's gated attention: eight query heads, two KV heads, 25 % rotary."""

    def __init__(self, config):
        super().__init__()
        self.head_dim = head_dim_of(config)
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.scale = self.head_dim**-0.5
        width = config.hidden_size
        self.q_proj = nn.Linear(width, self.heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, width, bias=False)
        self.q_norm = Qwen35RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen35RMSNorm(self.head_dim, config.rms_norm_eps)
        self.projected = None

    def combine(self):
        """Fold query, key and value into one projection, for the reason in ``Qwen35MLP``.

        Query carries its gate in a second block of rows, so the merged matrix is
        ``[2 * heads * head_dim, kv_rows, kv_rows]`` — three groups, split back out below.
        """
        modules = (self.q_proj, self.k_proj, self.v_proj)
        self.rows = [module.out_features for module in modules]
        self.projected = fuse(modules)
        del self.q_proj, self.k_proj, self.v_proj

    def forward(self, hidden, *, cos, sin, kv, slot, decode, flash, sdpa_decode, out, index):
        batch, length, _ = hidden.shape
        if self.projected is None:
            gated = self.q_proj(hidden)
            raw_key = self.k_proj(hidden)
            raw_value = self.v_proj(hidden)
        else:
            gated, raw_key, raw_value = self.projected(hidden).split(self.rows, dim=-1)
        # Normalise Q and K, rotate the partial dimensions and lift the gate out in one
        # launch; this is the chain ``q_norm`` -> ``apply_rope`` -> gate chunk unfolded.
        gated = gated.view(batch, length, self.heads, 2 * self.head_dim)
        query, key, gate = qk_norm_rope_gate(
            gated,
            raw_key,
            self.q_norm,
            self.k_norm,
            cos,
            sin,
            heads=self.heads,
            kv_heads=self.kv_heads,
            head_dim=self.head_dim,
            rotary_dim=2 * cos.shape[-1],
        )
        value = raw_value.view(batch, length, self.kv_heads, self.head_dim)

        if decode:
            if length == 1:
                # Every tensor here is length-major: ``[batch, length, head, dim]``.
                kv.write_decode(slot, index, key[:, 0], value[:, 0])
                row = query[:, 0].squeeze(0)
                if sdpa_decode:
                    result = masked_decode_attention(row, kv, slot, self.scale, kv.max_seq, out)
                else:
                    result = decode_attention(row, kv, slot, self.scale, out)
                attn = result.view(batch, 1, -1)
            else:
                # A verification block: write every row, then attend causally over the cache.
                kv.write_decode(slot, index, key[0], value[0])
                result = extend_attention(query[0], kv, slot, self.scale)
                attn = result.reshape(batch, length, -1)
        else:
            kv.write_prefill(slot, key, value)
            with prefill_context(flash):
                fused = F.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    is_causal=True,
                    enable_gqa=True,
                    scale=self.scale,
                )
            attn = fused.transpose(1, 2).reshape(batch, length, -1)

        return self.o_proj(attn * torch.sigmoid(gate))


class DecoderLayer(nn.Module):
    """One physical layer: ``residual + mixer(norm(x))``, then ``residual + mlp(norm(x))``."""

    def __init__(self, config, index):
        super().__init__()
        self.block_type = config.layer_types[index]
        if self.block_type == "linear_attention":
            self.linear_attn = NativeGatedDeltaNet(config)
        else:
            self.self_attn = FullAttention(config)
        self.mlp = Qwen35MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = Qwen35RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen35RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden, *, cos, sin, kv, gdn, kv_slot, gdn_slot, decode, flash, sdpa_decode, out, index):
        residual = hidden
        hidden = self.input_layernorm(hidden)
        if self.block_type == "linear_attention":
            hidden = self.linear_attn(hidden, cache=gdn, slot=gdn_slot, decode=decode)
        else:
            hidden = self.self_attn(
                hidden,
                cos=cos,
                sin=sin,
                kv=kv,
                slot=kv_slot,
                decode=decode,
                flash=flash,
                sdpa_decode=sdpa_decode,
                out=out,
                index=index,
            )
        # The residual add and the norm that reads it are one launch; the MLP then starts
        # from the normalised sum and the layer returns the sum plus its output.
        residual, hidden = self.post_attention_layernorm.add_norm(residual, hidden)
        return residual + self.mlp(hidden)


class LoopedQwen35(nn.Module):
    """The looped backbone: physical blocks, per-visit caches and the injection."""

    def __init__(self, config, *, depth, injection, device, dtype, context, flash):
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.layout = logical_layout(depth)
        if len(config.layer_types) != 24:
            raise ValueError(
                f"the Flash loop needs the 24-layer Qwen3.5 checkpoint, not {len(config.layer_types)} layers"
            )
        self.blocks = nn.ModuleList(DecoderLayer(config, index) for index in range(24))
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.norm = Qwen35RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.injection = injection
        self.flash = flash

        # First full-attention visit of a physical layer owns its KV slot, in visit order.
        core = tuple(range(8, 16))
        boundary = tuple(core[0] + visit * len(core) for visit in range(depth))
        self.boundary_visits = frozenset(boundary)
        # One cache per *visit*, not per physical layer: the repeated core layers share their
        # weights but not their keys and values. Sharing the slot made each core visit read the
        # rows its sibling visit had written, which prefill hid (a visit rewrites the whole
        # range before reading it) and every decode step exposed.
        kv_slots, gdn_slots, kv_count, gdn_count = [], [], 0, 0
        for visit, physical in enumerate(self.layout):
            if config.layer_types[physical] == "full_attention":
                kv_slots.append(kv_count)
                gdn_slots.append(-1)
                kv_count += 1
            else:
                kv_slots.append(-1)
                gdn_slots.append(gdn_count)
                gdn_count += 1
        self.kv_slots = tuple(kv_slots)
        self.gdn_slots = tuple(gdn_slots)
        self.kv_count = kv_count
        self.gdn_count = gdn_count
        self.context = context

        self.table = RotaryEmbedding(
            head_dim_of(config),
            rotary_dim(head_dim_of(config), config),
            context + 8,
            default_rope_theta(config),
            dtype,
            device,
        )
        self.register_buffer(
            "attn_out",
            torch.empty(config.num_attention_heads, head_dim_of(config), dtype=dtype, device=device),
            persistent=False,
        )
        self.sdpa_decode = decode_mode() == "sdpa"

    def forward(self, input_ids, positions, *, decode, taps=None):
        hidden = self.embed(input_ids)
        cos, sin = self.table(positions)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        # The KV length advances exactly once per step: every full-attention visit of this
        # step writes the same position and reads the same length. A verification block
        # advances it by its whole width in one go.
        index = self._kv.begin_decode(hidden.shape[1]) if decode else None
        if not decode:
            self._kv.begin_prefill(input_ids.shape[1])
        injection = self.injection
        write = None
        for visit, physical in enumerate(self.layout):
            if visit in self.boundary_visits:
                if write is None:
                    write = F.linear(hidden, injection.projection) * injection.scale
                    state = injection.initial_state[positions]
                else:
                    state = hidden
                hidden = inject(state, injection.decay, write, injection.ortho_eps)
            hidden = self.blocks[physical](
                hidden,
                cos=cos,
                sin=sin,
                kv=self._kv,
                gdn=self._gdn,
                kv_slot=self.kv_slots[visit],
                gdn_slot=self.gdn_slots[visit],
                decode=decode,
                flash=self.flash,
                sdpa_decode=self.sdpa_decode,
                out=self.attn_out,
                index=index,
            )
            if taps is not None and visit in taps:
                # Speculative decoding reads the residual stream at the target layers the
                # draft model was trained on; keep every visit distinct, because the loop
                # runs the same physical layer twice.
                taps[visit] = hidden
        return self.norm(hidden)

    def attach(self, kv, gdn):
        """Bind the caches; the runner creates them once so their addresses stay fixed."""
        self._kv = kv
        self._gdn = gdn
        return self


def load_looped(checkpoint, *, device, dtype, context=DEFAULT_CONTEXT, depth=None, flash=None):
    """Load the released text tower into the looped backbone.

    Weights are read from the checkpoint's ``model.language_model.*`` prefix onto the meta
    device with ``assign=True``, so the model allocates exactly the released tensors once.
    """
    from transformers import Qwen3_5TextConfig

    checkpoint = Path(checkpoint)
    raw = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    options = dict(raw.get("text_config") or raw)
    depth = loop_depth() if depth is None else depth
    if len(options["layer_types"]) != 24:
        raise ValueError("the Flash loop needs the original 24-layer Qwen3.5-2B checkpoint")
    options["dtype"] = dtype
    config = Qwen3_5TextConfig(**options)

    with torch.device("meta"):
        model = LoopedQwen35(
            config, depth=depth, injection=None, device=device, dtype=dtype, context=context, flash=flash
        )
    model.injection = LoopInjection(checkpoint / "loop", config.hidden_size, context, dtype)

    state, packed, prefix = {}, {}, "model.language_model."
    for shard in sorted(checkpoint.glob("*.safetensors")):
        from safetensors.torch import load_file

        for name, value in load_file(str(shard)).items():
            if not name.startswith(prefix):
                raise ValueError(f"the checkpoint holds weights this runtime does not use: {name}")
            local = _rename(name[len(prefix) :])
            head, _, kind = local.rpartition(".")
            # A W8A8 checkpoint keeps the name ``weight`` but stores an int8 tensor there.
            if kind in PACKED_SUFFIXES or (kind == "weight" and value.dtype is torch.int8):
                packed.setdefault(head, {})[kind] = value
            else:
                state[local] = value.to(dtype)
    result = model.load_state_dict(state, strict=False, assign=True)
    if result.unexpected_keys:
        raise ValueError(f"the checkpoint keys do not match Qwen3.5: {sorted(result.unexpected_keys)[:4]}")
    if packed:
        from .quant import adopt, checkpoint_scheme

        scheme = checkpoint_scheme(raw)
        if scheme is None:
            raise ValueError(
                "the checkpoint holds packed weights but its config.json does not declare a compressed-tensors scheme"
            )
        for name, group in packed.items():
            if "weight_scale" not in group:
                raise ValueError(
                    f"{name}: the checkpoint stores {sorted(group)}; a quantized projection needs weight_scale"
                )
            # Weight-only checkpoints pack their integers; W8A8 stores int8 weights directly.
            if scheme.get("activations") is None and "weight_packed" not in group:
                raise ValueError(
                    f"{name}: the config declares weight-only quantization but the file has "
                    f"no weight_packed; int-quantized (W8A8) needs an int8 activation scheme"
                )
        model.packed_layers = adopt(model, packed, scheme)
        model.packed_bits = scheme["bits"]
        model.packed_activations = scheme.get("activations")
    stray = [name for name, tensor in model.named_parameters() if tensor.is_meta]
    if stray:
        raise ValueError(f"the checkpoint does not cover these parameters: {sorted(stray)[:4]}")

    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model, config, depth


def _rename(name):
    """Checkpoint name under ``model.language_model.`` -> this module's name."""
    match = re.match(r"layers\.(\d+)\.(.+)$", name)
    if match:
        return f"blocks.{match.group(1)}.{match.group(2)}"
    if name == "embed_tokens.weight":
        return "embed.weight"
    return name


__all__ = ["LoopedQwen35", "load_looped", "logical_layout", "LoopInjection"]
